# 다른 서버에서 이어하기

이 문서는 서버를 옮긴 뒤 LF 연구(V1–V16)를 그대로 이어가기 위한 안내다. 마지막에 코딩 에이전트에게 줄 프롬프트가 있다.

## 1. 무엇이 어디에 있나
| 위치 | 내용 |
|---|---|
| GitHub `archive/loop-folding-v16` | 코드, 설정, 계획, 결과표, 실험 기록 전부 |
| 백업 `results/` | V1–V15 결과(생성한 답, 측정값, 로그)와 V13 MATH train, V15 데이터. 폴더마다 `<폴더>_results.tar.gz` |
| 백업 `arrays/` | V2–V14의 문제별 측정 배열(`.npz`) 약 16GB. 옛 버전을 다시 분석할 때만 필요하고, `$LF_RAW`에 푼다 |
| 백업 `v16/` | V16 결과와 고정 구성의 계수 `lf_v16_coef.tar` |
| 백업 `old_coef/` | V2–V15의 최종 방법이 읽는 계수와 프로파일 182개, 약 63GB. `$LF_RAW`와 같은 폴더 구조이고, 체크섬은 `old_coef.sha256` |
| 백업 `setup/` | `datasets.tar.gz`(MATH-500 등), 두 환경의 패키지 목록, 서버의 작업 폴더 사본, 참고 코드 |

백업은 저장소에 없다. 생성한 답, 문제 원문, 계수는 공개 저장소에 올리지 않는다. 파일마다 `.sha256`이 있다.

**옛 버전 재현**: V11–V15의 최종 시험과 속도 측정에 쓴 구성, V2–V6의 최종 후보가 읽는 파일은 `old_coef/`에 있어 계수를 다시 맞추지 않아도 된다. V11, V13, V14는 시험 전에 고정한 sha256과 같다. V16의 S0 재현(`lf_v16_s0.py`)이 읽는 V14 계수도 들어 있다. 필요한 파일은 설정에서 이름을 찾아 골랐고, 새 서버에서 옛 버전을 실제로 돌려 보지는 않았다.

**옮기지 않은 것**: 적률(gram), 개발 중 탈락한 후보의 계수, 중간 텐서 약 6TB. 이름과 크기는 `results/<폴더>_not_kept.list`에 있다(`old_coef/`에 있는 것도 이 목록에는 남아 있다). 이 후보들을 다시 돌리려면 해당 버전의 적합 스크립트로 계수를 새로 맞춘다. 후보들의 결과 숫자는 `results/`에 있다.

## 2. 설치
GPU는 NVIDIA H200(드라이버 580)에서 썼다. 시간 수치는 GPU가 다르면 비교할 수 없다.

1. 저장소를 `archive/loop-folding-v16`으로 받는다.
2. Python 3.11 환경 두 개를 만든다. 목록은 `setup/env_kvp_pip.txt`, `setup/env_lf_pip.txt`다. `file://`로 적힌 두 패키지(`packaging`, `transformers`)는 같은 버전을 일반 경로로 설치한다.
   | 환경 | 쓰는 모델 | torch | transformers | triton |
   |---|---|---|---|---|
   | `kvp` | Ouro 1.4B, Ouro 2.6B, Huginn | 2.6.0+cu124 | 4.54.1 | 3.2.0 |
   | `lf` | Dory | 2.6.0+cu124 | 5.25.1 | 3.2.0 |

   Triton 커널 컴파일에 `gcc`가 필요하다. 채점에는 `math-verify==0.9.0`이 꼭 있어야 한다.
3. 모델을 [registry](../src/loopfold/registry.py)의 revision 그대로 받는다. Ouro 두 개와 Dory는 `$LF_MODELS/<local_name>`, Huginn은 Hugging Face 캐시에 둔다.
4. 환경 변수를 둔다.
   ```bash
   export LF_RAW=$HOME/lf_raw LF_DATA=$HOME/lf_data LF_MODELS=$HOME/lf_models HF_HUB_OFFLINE=1
   export LF_PY_KVP=<kvp 환경의 python> LF_PY_LF=<lf 환경의 python> CC=<gcc>
   ```
5. 백업을 푼다. 먼저 각 폴더에서 `shasum -a 256 -c *.sha256`으로 확인한다.
   ```bash
   mkdir -p $LF_RAW/lf_v16/{log,queue/done,queue/fail}
   tar -xzf setup/datasets.tar.gz -C $HOME
   for f in results/*_results.tar.gz v16/lf_v16_results.tar.gz; do tar -xzf $f -C $LF_RAW; done
   tar -xf v16/lf_v16_coef.tar -C $LF_RAW/lf_v16
   # 옛 버전(V2–V15)을 다시 돌릴 때만
   (cd old_coef && shasum -a 256 -c ../old_coef.sha256) && cp -R old_coef/* $LF_RAW/
   ```
   V16만 이어서 할 때 꼭 필요한 것은 데이터셋, `lf_v13_results`(MATH train), V16 결과와 계수다.

## 3. 정상인지 확인
`scripts/`에서 실행하고, Dory는 `$LF_PY_LF`, 나머지는 `$LF_PY_KVP`를 쓴다. 순서대로 통과해야 다음으로 간다.

1. **빠른 경로와 기준 경로가 같은가**: `python lf_v16_fastgate.py --model ouro14t --cfg ../configs/lf_v16/frozen_arms.json --arms ours` (네 모델 모두)
2. **연산이 있어야 할 곳에서만 작동하는가**: `python lf_v16_behave.py --model ouro14t --cfg ../configs/lf_v16/frozen_arms.json --arm ours` (Ouro 두 개와 Huginn)
3. **짧은 점검**: 네 모델마다
   `python lf_v16_gen.py --model M --frozen ../configs/lf_v16/frozen.json --cfg ../configs/lf_v16/frozen_arms.json --arms full_depth,depth_reduction,naive_parallel,ours --role dev_a --B 1 --n 2 --trace 2 --tag newserver`
   이어서 저장소 맨 위에서 `lf_v16_observe.py --tag newserver --role dev_a --out o.json`, `lf_v16_check.py --plan configs/lf_v16/frozen.json --observed o.json`이 PASS여야 한다.
4. 백업의 `gen/smoke3`와 답 토큰을 비교한다. GPU나 라이브러리가 다르면 뒤쪽에서 갈릴 수 있으므로, 다르면 원인을 기록하고 같은 서버 안의 결과끼리만 비교한다.

모델별 작업은 `lf_v16_q.py <gpu>`(GPU마다 하나)와 `lf_v16_guard.py`가 `$LF_RAW/lf_v16/queue`의 `.job` 파일을 이름순으로 처리한다.

## 4. 지금까지의 결론
[RESULTS_LF_V16.md](../RESULTS_LF_V16.md), [본 표](../results/lf_v16/MAIN_TABLE.md), [RUN_STATUS_LF_V16.md](../RUN_STATUS_LF_V16.md)를 먼저 읽는다. 이전 버전은 `RESULTS_LF_V*.md`와 [RESEARCH_HISTORY.md](../RESEARCH_HISTORY.md)에 있다.

- Ours는 Full보다 31–53% 빠르지만 Ouro에서 정확도가 3.6–8.4%p 떨어진다. 네 모델 모두 품질 조건(정확도 하락과 길이 초과율 증가가 각각 1%p 이내)에 못 미쳤다.
- Naive Parallel보다 확실히 낫다는 근거는 아직 없다. 가장 나은 2.6B(+3.0%p)도 p = .053이고, 1.4B·Huginn·Dory에서는 Naive보다 느리다.
- P·H·K를 켜고 끈 [비교](../results/lf_v16/ABLATION.md)(개발용 128문제)에서 모두 켠 것이 가장 좋은 모델은 1.4B와 Huginn뿐이고, Ouro에서는 P만 켜면 오히려 낮다.
- 1.4B에서 요소를 하나씩 정확한 값으로 바꾼 진단에서는 입력 예측(P)의 오차가 가장 컸다.

## 5. 지킬 것
- V16 구성은 MATH-500을 본 뒤이므로 더 고치지 않는다. 방법을 바꾸면 새 버전이고, 이미 본 MATH-500만으로 새 구성을 고르거나 주장하지 않는다.
- 고정한 소스(`src/loopfold`, 일부 `scripts/lf_v16_*`, `configs/lf_v16/frozen*.json`)를 고치면 test 실행이 거부된다. 새 실험은 새 파일에서 한다.
- 온라인 경로에 정답 KV, 정답 loss, oracle을 넣지 않는다. 신경망 훈련과 backbone 변경은 하지 않는다.
- 공개 저장소에 생성물, 문제 원문, 계수, 모델, 서버 경로, 비밀정보를 올리지 않는다. push와 추가 다운로드는 사용자 승인 뒤에 한다.

## 6. 새 서버의 에이전트에게 줄 프롬프트
```text
나는 training-free loop fold 연구를 하고 있어. 이전 서버를 비워서 이 서버에서 이어가려고 해.

저장소: https://github.com/heonniy/Loop-Folding , 브랜치 archive/loop-folding-v16
백업 폴더: <이 서버에 올려 둔 Loop-Folding-backup 경로>
쓸 수 있는 GPU: <번호>

먼저 docs/HANDOVER_NEW_SERVER.md를 끝까지 읽고, 그다음 RESULTS_LF_V16.md, results/lf_v16/MAIN_TABLE.md, RUN_STATUS_LF_V16.md, docs/LF_V16_METHOD_MATH500.md를 읽어줘.

할 일:
1. 안내서 2절대로 환경, 모델, 데이터, 계수를 준비해줘. 백업은 체크섬부터 확인하고, 모델이나 패키지를 내려받기 전에는 이름과 크기를 알려주고 내 승인을 받아줘.
2. 안내서 3절의 확인을 순서대로 하고, 통과 여부와 이전 서버와 다른 점을 표로 알려줘. 하나라도 실패하면 고치기 전에 원인을 먼저 설명해줘.
3. 여기까지 끝나면 멈추고, V16 결론과 남은 문제를 짧게 정리한 뒤 다음 실험을 나와 상의해줘. 새 실험을 마음대로 시작하지 마.

지킬 것:
- 안내서 5절을 지켜줘. 특히 계획대로 구현할 수 없으면 바꾸지 말고 먼저 물어봐줘.
- 목표에 못 미친 결과도 그대로 보고하고, 하지 않은 비교는 "안 함"이라고 적어줘.
- 다른 사람의 프로세스는 건드리지 말고, 네가 시작한 작업만 PID로 멈춰줘.
- 긴 실험 중에는 실패, 멈춤, 빈 GPU를 계속 확인하고 바로 알려줘.
- 답은 한국어로, 쉬운 말로 해줘.
```
