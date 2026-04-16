# Korean OCR Extractor

PDF/이미지에서 텍스트를 추출한 뒤, 단순 OCR 결과를 그대로 쓰지 않고
한글 가능성(음절 중심) + 혼동 문자 치환 + 사용자 사전으로 후보를 재평가해
더 읽기 쉬운 `.txt`를 만드는 스크립트입니다.

## 설치

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

추가로 시스템에 **Tesseract OCR**과 `kor` 언어 데이터가 설치되어 있어야 합니다.

## 사용법

```bash
python korean_ocr_extractor.py input.pdf output.txt --dict domain_words.txt
```

### 주요 옵션

- `--force-ocr`: PDF에 내장 텍스트가 있어도 OCR 강제 수행
- `--conf-threshold 70`: 이 신뢰도 이하 단어만 보정
- `--max-substitutions 2`: 단어별 혼동문자 치환 최대 횟수
- `--lang kor+eng`: Tesseract 언어 설정

## 동작 개요

1. PDF면 내장 텍스트를 우선 추출(가능 시).
2. 실패하거나 이미지 기반 문서면 OCR 수행.
3. 저신뢰 토큰에 대해 혼동 문자 후보를 생성.
4. 한글 비율 + 사전 매칭으로 최고 점수 후보 선택.
5. 텍스트 파일로 저장.

## 한계

- 고급 언어모델(Transformer/형태소 기반 문맥 재랭킹)은 아직 미포함.
- OCR 엔진이 문자별 top-k 후보를 제공하지 않으면 보정 폭이 제한됨.
