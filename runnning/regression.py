import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

current_file = os.path.abspath(__file__)
run_dir = os.path.dirname(current_file)
project_root = os.path.dirname(run_dir)
TRAIN_PATH = os.path.join(project_root, 'data', 'train.csv')
TEST_PATH = os.path.join(project_root, 'data', 'test.csv')

# 1. 데이터 로드 (파일 경로에 맞춰 수정)
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

# 2. 전처리 파이프라인 구성
categorical_features = ['sex', 'smoker', 'region']
numerical_features = ['age', 'bmi', 'children']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numerical_features),
        ('cat', OneHotEncoder(drop='first'), categorical_features)
    ])

# 3. 모델 선택 및 파이프라인 연결 (Random Forest)
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42))
])

# 4. 학습
X = train.drop(columns=['charges'])
y = train['charges']

# 2. 테스트 데이터 준비 (id가 없으므로 복사본 그대로 사용)
test_X = test.copy()

# 3. 모델 학습 및 예측 (기존 코드 유지)
model.fit(X, y)
predictions = model.predict(test_X)

# 4. 제출용 테이블 만들기 (인덱스를 id로 활용)
submission = pd.DataFrame({
    'id': test.index,       # 0부터 시작하는 행 번호를 id로 사용
    'charges': predictions
})

# 5. 파일 저장
submission.to_csv('submission_final.csv', index=False)

print("✅ 제출 파일 생성 완료!")
print(submission.head()) # 결과 확인