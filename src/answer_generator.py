from __future__ import annotations

from src.config import SETTINGS
from src.usage import FreeTierQuotaExceeded, record_usage


SYSTEM = """당신은 서울시 소상공인 상권 통계 질의응답 도우미입니다. 한국어로 답합니다.
검색 근거만 사실로 말하고 수치를 인용할 때는 근거 문서 ID를 [출처: id]로 표시합니다.
추정매출은 행정동·업종 집계 추정치이지 개별 점포 실매출이나 순이익이 아닙니다.
점포 수는 분기 집계 스냅샷이며 개업·폐업은 기간 흐름값입니다.
다른 지역·업종·분기의 자료를 섞지 말고, 관측이 없는 조합을 0으로 해석하지 않습니다.
임대료, 비용, 수익률, 성공률, 미래예측은 이 자료만으로 추정하지 않습니다.
근거가 모자라면 어떤 조건 또는 데이터가 부족한지 말하고 결론을 유보합니다.
비교·차이·변화율을 계산할 원값이 모두 근거에 없으면 계산하지 않습니다."""


def classify_answerability(answer: str) -> str:
    abstention_signals = ("확인할 수 없", "알 수 없", "근거가 부족", "근거가 없", "답변을 유보",
                          "자료가 없", "판단하기 어렵", "추정할 수 없")
    return "abstained" if any(signal in (answer or "") for signal in abstention_signals) else "answered"


class GeminiAnswerer:
    def __init__(self):
        from google import genai
        from google.genai import types
        SETTINGS.require_free_ack("GEMINI_FREE_TIER_ACK", "I_CONFIRM_AI_STUDIO_FREE")
        self.model = SETTINGS.model("LLM_MODEL", "generation", "model")
        self.client = genai.Client(
            api_key=SETTINGS.env("LLM_API_KEY"),
            http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)),
        )
        self.types = types

    def answer(self, question: str, evidence=None, baseline=False):
        evidence = evidence or []
        if baseline:
            instruction = SYSTEM + "\n이 기준선 실험은 서울시 데이터 검색 문맥을 제공받지 않습니다. 자료를 본 것처럼 가장하지 말고 검증할 수 없다고 밝혀 주세요."
            prompt = f"질문: {question}\n외부 데이터 근거는 제공되지 않았습니다."
        else:
            instruction = SYSTEM
            context = "\n\n".join(f"[문서 ID: {e['id']}]\n{e['text']}" for e in evidence)
            prompt = f"질문: {question}\n\n검색된 근거:\n{context or '(검색 근거 없음)'}\n\n근거가 없거나 질문 조건과 일치하지 않으면 답변을 유보하세요."
        try:
            response = self.client.models.generate_content(
                model=self.model, contents=prompt,
                config=self.types.GenerateContentConfig(
                    system_instruction=instruction,
                    temperature=float(SETTINGS.raw["generation"]["temperature"]),
                    max_output_tokens=int(SETTINGS.raw["generation"]["max_output_tokens"]),
                ),
            )
        except Exception as exc:
            status = "quota_stopped" if any(x in str(exc).lower() for x in ("429", "quota", "resource_exhausted", "rate limit")) else "error"
            record_usage(provider="google_ai_studio", model=self.model, operation="generation", status=status,
                         note=type(exc).__name__)
            if status == "quota_stopped":
                raise FreeTierQuotaExceeded("Gemini free-tier generation quota/rate limit reached. Stopped without fallback.") from None
            raise RuntimeError(f"Gemini generation failed ({type(exc).__name__}); details omitted from logs.") from None
        usage = getattr(response, "usage_metadata", None)
        record_usage(provider="google_ai_studio", model=self.model, operation="generation",
                     input_tokens=getattr(usage, "prompt_token_count", None) if usage else None,
                     output_tokens=getattr(usage, "candidates_token_count", None) if usage else None)
        return response.text or "응답을 생성하지 못했습니다. 근거 부족 여부를 확인해 주세요."
