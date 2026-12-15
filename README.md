# 분광 관측 없이, 사진 정보만으로 천체 분류하기

기계학습실습 기말 개별프로젝트 — SDSS17 데이터로 천체가 **은하(GALAXY) · 별(STAR) · 퀘이사(QSO)** 중 무엇인지 분류합니다.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Haenoo97/sdss-star-classification/blob/main/sdss_classification.ipynb)

---

## 실행 방법 (Google Colab 기준)

1. 위의 **Open in Colab** 버튼을 클릭합니다.
   - 버튼 대신 직접 열려면: Colab → `파일` → `노트북 열기` → `GitHub` 탭 → `https://github.com/Haenoo97/sdss-star-classification` 입력 → `sdss_classification.ipynb` 선택
2. 메뉴에서 **`런타임` → `모두 실행`** 을 클릭합니다.
3. "이 노트북은 Google에서 작성하지 않았습니다"라는 경고 창이 나오면 **계속 실행**(Run anyway)을 선택합니다.
4. 마지막 셀까지 실행되면 완료입니다 (CPU 런타임 기준 약 2~3분).

**데이터를 따로 업로드할 필요가 없습니다.** 노트북 첫 번째 코드 셀이 이 저장소를 Colab으로 내려받고(`git clone`), 저장소 폴더로 이동하여 `data/star_classification.csv`를 읽습니다.
GPU는 필요 없습니다. 사용 라이브러리(pandas, numpy, matplotlib, seaborn, scikit-learn, lightgbm)는 Colab에 기본으로 들어 있으며, LightGBM이 없는 환경이면 첫 셀에서 자동으로 설치합니다.

### 로컬(Jupyter)에서 실행할 경우
```bash
git clone https://github.com/Haenoo97/sdss-star-classification.git
cd sdss-star-classification
pip install pandas numpy matplotlib seaborn scikit-learn lightgbm
jupyter notebook sdss_classification.ipynb
```
노트북은 `data/star_classification.csv`가 있는 저장소 폴더에서 실행해야 합니다.

## 폴더 구조
```
├── README.md
├── sdss_classification.ipynb      # 전체 코드와 설명 (실행 결과 포함)
└── data/
    └── star_classification.csv    # SDSS17 데이터 (100,000행, 16.8MB)
```

---

## 문제 정의

| 항목 | 내용 |
|---|---|
| 문제 | 천체의 **사진(측광) 정보만으로** 은하(0) · 별(1) · 퀘이사(2) 분류 (다중 분류) |
| 입력 | r 밝기 + 색지수 4개 (u−g, g−r, r−i, i−z) |
| 평가 | 정확도(Accuracy) + 클래스별 정답률 |

**적색편이(redshift)를 입력에서 제외한 이유**
1. **정답 누수**: 천체 종류(정답)와 적색편이는 같은 분광 분석 과정에서 함께 결정됩니다. 별은 적색편이가 모두 약 ±0.004 범위에 있어, 값 안에 정답이 들어 있습니다.
2. **예측 시점에 없는 정보**: 적색편이를 알려면 분광 관측이 필요하고, 분광을 하면 종류도 이미 알게 됩니다.
3. **머신러닝이 필요 없어짐**: 적색편이만 보는 규칙 2줄로도 정확도 0.946입니다.

SDSS의 사진 관측 천체는 수억 개, 분광 관측은 수백만 개 수준이므로, 사진만으로 분류하는 모델은 아직 분광하지 않은 천체에 활용할 수 있습니다.
같은 이유로 관측 기록 번호(plate, MJD 등 — 이것만으로도 정확도 0.74), ID, 하늘 위치도 제외했습니다.

## 해결 과정
1. 데이터 확인 · 측정 오류(-9999) 1행 제거
2. 학습 80% / 테스트 20% 분할 (stratify), 모든 비교는 학습 데이터에서 5-fold 교차검증
3. 문제 정의 근거 실험 (적색편이 포함 / 관측 기록 번호만 / 사진 정보만)
4. 특성공학: 밝기 상관 히트맵 → 색지수 생성 → 특성 조합 비교
5. 모델 비교: 로지스틱 회귀, KNN, 결정트리, RandomForest, LightGBM (기본 설정)
6. 정보 한계 확인: 모델 간 예측 일치율, soft Voting
7. 최종 테스트 평가 및 적색편이 포함 모델(참고 상한)과 비교
8. permutation importance로 특성 중요도 확인

## 주요 결과

| 구분 | 정확도 |
|---|---|
| 기준선 (전부 은하로 예측) | 0.594 |
| 밝기 5개 (교차검증) | 0.861 |
| r + 색지수 4개 (교차검증) | 0.885 |
| **최종 모델 RandomForest (테스트)** | **0.886** |
| 참고 상한: 적색편이 포함 (테스트) | 0.979 |

- 같은 정보라도 색지수로 표현을 바꾸면 약 2.4%p 향상
- 모델 간 차이와 앙상블 효과는 0.3%p 수준 → 남은 오류는 사진 정보 자체의 한계
- 별이 분광 없이 가장 구분하기 어려움 (정답률 0.776, 적색편이 포함 시 0.998)

라이브러리 버전에 따라 수치가 소수점 셋째 자리에서 조금 다를 수 있습니다.

## 데이터 출처
- fedesoriano. (January 2022). *Stellar Classification Dataset - SDSS17*. Kaggle. https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17
- 원 자료: Sloan Digital Sky Survey (SDSS) Data Release 17 — SDSS 공개 데이터
