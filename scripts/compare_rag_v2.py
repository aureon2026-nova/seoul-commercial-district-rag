"""Local exact-cosine Basic vs Multilevel v2 evaluation; no Pinecone access."""
from __future__ import annotations
import argparse, csv, hashlib, json, re, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.answer_generator import GeminiAnswerer, classify_answerability
from src.config import SETTINGS
from src.embedding import GeminiEmbedder, text_fingerprint
from src.usage import FreeTierQuotaExceeded, usage_context

OUT = ROOT / "data/results/rag_comparison"
QIDS = ["Q001","Q002","Q007","Q013","Q014","Q019","Q020","Q021","Q023","Q024"] + [f"Q{i:03}" for i in range(25,31)]
CORPORA = {"basic": ROOT / "data/reduction_v2/rag_corpus_basic_v2.jsonl",
           "multilevel": ROOT / "data/reduction_v2/rag_corpus_multilevel_v2.jsonl"}
MODEL, DIM, TASK, TOP_K = "gemini-embedding-001", 512, "RETRIEVAL_DOCUMENT", 5
SUMMARY_TYPES = {
    "industry_quarter_summary": {"sales_time_series","stores_time_series"},
    "comparison_or_derived_summary": {"matched_sales_store_comparison","sales_time_series","stores_time_series"},
    "rank_summary": {"sales_industry_ranking","stores_industry_ranking"},
}

def jsonl(path):
    return [json.loads(x) for x in path.open(encoding="utf-8") if x.strip()]

def evidence_keys(gt):
    out=set()
    for k in json.loads(gt.get("evidence_keys_json") or "[]"):
        vals=(k.get("기준_년분기_코드"),k.get("행정동_코드"),k.get("서비스_업종_코드"))
        if all(vals): out.add("|".join(vals))
    return out

def doc_keys(doc):
    return {x.strip() for x in str(doc.get("metadata",{}).get("source_key") or "").split(",") if x.strip()}

def relevant_docs(q, gt, docs, multi):
    keys=evidence_keys(gt)
    rel={d["id"] for d in docs if d.get("metadata",{}).get("doc_type") in {"sales_row","stores_row"}
         and d.get("metadata",{}).get("source_key") in keys}
    if multi and keys:
        label=q.get("multi_level_rag_evidence_type","")
        allowed=set().union(*(v for k,v in SUMMARY_TYPES.items() if k in label))
        rel.update(d["id"] for d in docs if d.get("metadata",{}).get("doc_type") in allowed and doc_keys(d)&keys)
    return rel

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--answers",action="store_true",help="generate 32 Basic/Multilevel answers; saves after every response")
    args=ap.parse_args(); OUT.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).isoformat()
    qs={r["question_id"]:r for r in csv.DictReader((ROOT/"data/processed/experiment_questions.csv").open(encoding="utf-8-sig"))}
    gs={r["question_id"]:r for r in csv.DictReader((ROOT/"data/processed/experiment_ground_truth.csv").open(encoding="utf-8-sig"))}
    questions=[qs[i] for i in QIDS]
    docs={s:jsonl(p) for s,p in CORPORA.items()}
    for s in docs:
        if len({d["id"] for d in docs[s]})!=len(docs[s]): raise RuntimeError(f"duplicate corpus IDs: {s}")
    basic_ids={d["id"] for d in docs["basic"]}; multi_ids={d["id"] for d in docs["multilevel"]}
    if not basic_ids<=multi_ids: raise RuntimeError("basic corpus is not a subset of multilevel corpus")

    vectors={}; fps={}; vector_errors=[]
    for p in sorted((ROOT/"data/cache/v2_embedding_shards").glob("shard-*.npz")):
        with np.load(p,allow_pickle=False) as a:
            for i,docid in enumerate(a["ids"].astype(str)):
                if docid in vectors: vector_errors.append("duplicate_id")
                vectors[docid]=a["vectors"][i].astype(np.float32); fps[docid]=str(a["fingerprints"][i])
                if str(a["models"][i])!=MODEL or int(a["dimensions"][i])!=DIM or str(a["task_types"][i])!=TASK: vector_errors.append("metadata")
    docmap={d["id"]:d for ds in docs.values() for d in ds}
    missing=set(docmap)-set(vectors); extra=set(vectors)-set(docmap)
    badfp={i for i,d in docmap.items() if i in fps and fps[i]!=text_fingerprint(d["text"],MODEL,DIM)}
    if vector_errors or missing or extra or badfp:
        raise RuntimeError(f"Vector-ID validation failed: errors={len(vector_errors)} missing={len(missing)} extra={len(extra)} fingerprint={len(badfp)}")
    vector_validation={"vectors":len(vectors),"unique":len(vectors),"missing":0,"extra":0,"fingerprint_mismatch":0,"dimension":DIM,"model":MODEL,"task_type":TASK}

    cache_path=OUT/"query_embeddings.npz"; cache={}
    if cache_path.exists():
        with np.load(cache_path,allow_pickle=False) as a:
            cache={str(qid):(str(fp),v.astype(np.float32)) for qid,fp,v in zip(a["question_ids"],a["fingerprints"],a["vectors"])}
    def save_cache():
        tmp=cache_path.with_suffix(".tmp.npz"); ids=sorted(cache)
        np.savez_compressed(tmp,question_ids=np.asarray(ids,dtype="U8"),fingerprints=np.asarray([cache[i][0] for i in ids],dtype="U64"),vectors=np.asarray([cache[i][1] for i in ids],dtype=np.float32)); tmp.replace(cache_path)
    embedder=None; query_cache_hits=0; query_vectors_generated=0
    legacy_cache={}
    legacy_path=SETTINGS.path("embedding_cache")/"query_vectors.npz"
    if legacy_path.exists():
        with np.load(legacy_path,allow_pickle=False) as a:
            legacy_cache={str(k):v.astype(np.float32) for k,v in zip(a["ids"],a["vectors"])}
    for q in questions:
        qid=q["question_id"]; fp=hashlib.sha256(f"{MODEL}|{DIM}|RETRIEVAL_QUERY|{q['question']}".encode()).hexdigest()
        if qid in cache and cache[qid][0]==fp and cache[qid][1].shape==(DIM,):
            query_cache_hits+=1; continue
        old_key=hashlib.sha256(f"{MODEL}|{DIM}|{q['question']}".encode()).hexdigest()
        if old_key in legacy_cache:
            vector=legacy_cache[old_key]; query_cache_hits+=1
        else:
            if embedder is None: SETTINGS.require_gemini_provider(); embedder=GeminiEmbedder()
            vector=embedder.embed_query(q["question"]).astype(np.float32); query_vectors_generated+=1
        cache[qid]=(fp,vector); save_cache()

    retained_basic_keys={d.get("metadata",{}).get("source_key") for d in docs["basic"] if d.get("metadata",{}).get("doc_type") in {"sales_row","stores_row"}}
    excluded=[]; eligible_questions=[]
    for q in questions:
        if q["answerability"]=="answerable":
            needed=evidence_keys(gs[q["question_id"]])
            absent=sorted(needed-retained_basic_keys)
            if not needed or absent:
                excluded.append({"question_id":q["question_id"],"reason":"ground-truth evidence keys could not be fully recovered in reduced source rows","missing_keys":absent})
                continue
        eligible_questions.append(q)
    questions=eligible_questions

    results=[]; metric_rows=[]
    for q in questions:
        qid=q["question_id"]; gt=gs[qid]
        if q["answerability"]!=gt["answerability"]: raise RuntimeError(f"ground truth mismatch: {qid}")
        keys=evidence_keys(gt)
        for system,corpus in docs.items():
            rel=relevant_docs(q,gt,corpus,system=="multilevel")
            docvec=np.stack([vectors[d["id"]] for d in corpus]); norms=np.linalg.norm(docvec,axis=1)
            if np.any(norms==0) or not np.isfinite(docvec).all(): raise RuntimeError(f"invalid vector: {system}")
            docvec/=norms[:,None]; query=cache[qid][1]; query=query/max(float(np.linalg.norm(query)),1e-12)
            scores=docvec@query; indices=np.argsort(-scores,kind="stable")[:TOP_K]
            hits=[{"rank":rank+1,"id":corpus[int(i)]["id"],"score":float(scores[int(i)]),"doc_type":corpus[int(i)]["metadata"].get("doc_type"),"source_key":corpus[int(i)]["metadata"].get("source_key"),"text":corpus[int(i)]["text"],"metadata":corpus[int(i)]["metadata"]} for rank,i in enumerate(indices)]
            ranks=[h["rank"] for h in hits if h["id"] in rel]
            sufficient=bool(keys) and (q["answerability"]=="answerable")
            row={"run_timestamp_utc":stamp,"question_id":qid,"system":system,"question":q["question"],"answerability":q["answerability"],"metric":"exact_cosine_local","embedding_model":MODEL,"dimension":DIM,"query_task_type":"RETRIEVAL_QUERY","top_k":TOP_K,"relevant_document_ids":sorted(rel),"hits":hits,"corpus_sufficient_evidence":sufficient,"sufficiency_basis":"explicit GT composite keys + retained source rows; Multilevel summary provenance admitted only when specified by its GT evidence label" if sufficient else gt.get("required_data_missing","no GT evidence keys; candidate hits are not evidence of answerability")}
            results.append(row)
            if q["answerability"]=="answerable": metric_rows.append({"question_id":qid,"system":system,"hit_at_1":int(bool(ranks and ranks[0]<=1)),"hit_at_3":int(bool(ranks and ranks[0]<=3)),"hit_at_5":int(bool(ranks)),"mrr_at_5":1/ranks[0] if ranks else 0.0,"relevant_count":len(rel),"retrieved_relevant_ids":";".join(h["id"] for h in hits if h["id"] in rel)})
    with (OUT/"retrieval_results.jsonl").open("w",encoding="utf-8") as f:
        for r in results: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    with (OUT/"retrieval_metrics.csv").open("w",encoding="utf-8-sig",newline="") as f:
        fields=list(metric_rows[0]); w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(metric_rows)
    summary=[]
    for system in docs:
        rows=[r for r in metric_rows if r["system"]==system]
        summary.append({"system":system,"n":len(rows),**{k:float(np.mean([x[k] for x in rows])) if rows else None for k in ("hit_at_1","hit_at_3","hit_at_5","mrr_at_5")}})
    manifest={"timestamp_utc":stamp,"corpora":{"basic":len(docs['basic']),"multilevel":len(docs['multilevel'])},"vector_validation":vector_validation,"query_cache_entries":len(cache),"query_embedding_cache_hits":query_cache_hits,"query_embedding_vectors_generated_this_run":query_vectors_generated,"top_k":TOP_K,"cosine":"local exact cosine; same cached query vector used for both corpora","relevance_mapping":"GT evidence composite keys map to row IDs; Multilevel aggregate IDs added only by explicit GT evidence-type labels and source_key provenance","answerable_question_ids":[q['question_id'] for q in questions if q['answerability']=='answerable' and evidence_keys(gs[q['question_id']])],"excluded":excluded,"retrieval_macro_metrics":summary,"unanswerable_note":"All Q025-Q030 have empty GT evidence keys and required_data_missing declarations; retrieved candidates are not evidence of answerability. Corpus only contains sales/store source rows and derived statistics.","production_latency":"Not measured; local cosine timings are not Pinecone production latency."}
    (OUT/"retrieval_summary.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")

    if args.answers:
        answer_path=OUT/"answer_results.jsonl"; done=set(jsonl(answer_path)) if answer_path.exists() else []
        done={(r.get("question_id"),r.get("system")) for r in done if r.get("outcome")}
        answerer=GeminiAnswerer(); stop=False
        with answer_path.open("a",encoding="utf-8") as f:
            for q in questions:
                qid=q["question_id"]
                for system in docs:
                    if (qid,system) in done: continue
                    retrieval=next(r for r in results if r["question_id"]==qid and r["system"]==system)
                    ev=[{"id":h["id"],"text":h["text"]} for h in retrieval["hits"]]
                    try:
                        with usage_context(f"rag-v2-eval:{stamp}:{qid}:{system}"): answer=answerer.answer(q["question"],ev)
                        detected=classify_answerability(answer); gt=gs[qid]
                        if q["answerability"]=="insufficient_evidence": outcome="correct_abstention" if detected=="abstained" else "incorrect_non_abstention"
                        else:
                            calcs=json.loads(gt.get("calculations_json") or "[]"); targets=[]
                            def add(v):
                                if isinstance(v,(int,float)) and not isinstance(v,bool): targets.append(round(v,1) if isinstance(v,float) and not v.is_integer() else int(v))
                            def flatten(v):
                                if isinstance(v,dict):
                                    for x in v.values(): flatten(x)
                                elif isinstance(v,list):
                                    for x in v: flatten(x)
                                else: add(v)
                            raw_values=json.loads(gt.get("evidence_values_json") or "[]")
                            if len(raw_values)<=10:
                                for item in raw_values:
                                    if "values" in item: flatten(item["values"])
                            for c in calcs:
                                if "top5" in c:
                                    for x in c["top5"]:
                                        if len(x)>2: add(x[2])
                                for k in ("results_by_quarter","values","results"):
                                    if k in c: flatten(c[k])
                                for k in ("a","b","q1","q4","result","display_pct","change_pct"):
                                    if k in c: add(c[k])
                                if "result_pct" in c and "display_pct" not in c: add(c["result_pct"])
                            targets=sorted(set(targets),key=float)
                            clean=re.sub(r"\s*\[출처:\s*[^\]]+\]","",answer or "")
                            nums={int(float(x.replace(',',''))) if float(x.replace(',','')).is_integer() else float(x.replace(',','')) for x in re.findall(r"(?<![A-Za-z0-9])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?",clean)}
                            matched=[x for x in targets if x in nums]
                            outcome="insufficient_evidence" if detected=="abstained" else "correct" if targets and len(matched)==len(targets) else "incorrect"
                        result={"timestamp_utc":stamp,"question_id":qid,"system":system,"question":q["question"],"answerability_expected":q["answerability"],"answerability_detected":detected,"outcome":outcome,"answer":answer,"evidence_document_ids":[h["id"] for h in retrieval["hits"]],"numeric_targets":targets if q["answerability"]=="answerable" else [],"model":answerer.model}
                        f.write(json.dumps(result,ensure_ascii=False)+"\n"); f.flush(); done.add((qid,system)); time.sleep(4.1)
                    except FreeTierQuotaExceeded as exc:
                        f.write(json.dumps({"question_id":qid,"system":system,"status":"quota_stopped","error":str(exc)},ensure_ascii=False)+"\n"); f.flush(); stop=True; break
                    except Exception as exc:
                        f.write(json.dumps({"question_id":qid,"system":system,"status":"error","error_type":type(exc).__name__},ensure_ascii=False)+"\n"); f.flush(); stop=True; break
                if stop: break
        ar=[r for r in jsonl(answer_path) if r.get("outcome")]
        counts={}
        for r in ar: counts[(r["system"],r["outcome"])]=counts.get((r["system"],r["outcome"]),0)+1
        with (OUT/"answer_metrics.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=["system","outcome","count"]);w.writeheader()
            for (system,outcome),count in sorted(counts.items()): w.writerow({"system":system,"outcome":outcome,"count":count})
        manifest["answer_generation_attempted"]=True;manifest["answer_generation_stopped"]=stop;manifest["answer_pairs_completed"]=len(done)
        (OUT/"retrieval_summary.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(OUT.relative_to(ROOT)),"vector_validation":vector_validation,"query_vectors_cached":len(cache),"retrieval_metrics":summary,"answers_requested":args.answers},ensure_ascii=False,indent=2))

if __name__=="__main__": main()
