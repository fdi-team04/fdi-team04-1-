"""2026년 평가 데이터 생성.
Quant 폴더에서 python src/build_dataset_2026.py [--raw-dir ...] [--proc-dir ...] [--drive-url ...]
(Docker: 저장소 맨 위에서 docker compose run --rm pipeline python src/build_dataset_2026.py)
외부 데이터는 미리 수집된 CSV 사용. 01·02·03(03_join_news)의 함수와 설정을 그대로 써서
train·test(동결 모델 입력)와 같은 계산으로 만든다.
"""
from pathlib import Path
import argparse
import importlib
import warnings
import pandas as pd
import yaml

QUANT = Path(__file__).resolve().parent.parent
CONFIG_PATH = QUANT / "config.yaml"

with CONFIG_PATH.open(encoding="utf-8") as config_file:
    cfg = yaml.safe_load(config_file)

RAW = QUANT / cfg["data_dir"] / "raw"
PROC = QUANT / cfg["data_dir"] / "processed"

WIDE = {
    'adjusted_monthly_return': 'adjusted_monthly_return',
    'company_name': 'company_name', 'isin': 'isin',
    'raw_month_end_market_cap': 'market_cap',
    'raw_month_end_price': 'end_price',
    'raw_month_end_shares_outstanding': 'shares_outstanding',
}
KEY = ['Month', 'Stock_Code']

# 교수님의 2026년 배포 데이터 Google Drive 폴더 링크 (선택)
DRIVE_URL = None # 예: 'https://drive.google.com/drive/folders/...'

# Feature 기준 월과 배포 데이터(수익률) 기준 월을 분리
START, END = pd.Timestamp('2025-12-01'), pd.Timestamp('2026-05-01')
RAW_START, RAW_END = pd.Timestamp('2026-01-01'), pd.Timestamp('2026-06-01')


def read_csv(path):
    return pd.read_csv(path, encoding='utf-8-sig', dtype={
        'Stock_Code': 'string', 'ticker': 'string', 'code': 'string'})


def normalize(df):
    df = df.copy()
    df['Month'] = pd.to_datetime(df['Month'], format='mixed').dt.to_period('M').dt.to_timestamp()
    df['Stock_Code'] = df['Stock_Code'].astype('string').str.strip().str.replace(r'^A(?=\d+$)', '', regex=True).str.replace(r'\.0$', '', regex=True).str.zfill(6)
    if df[KEY].isna().any().any() or df.duplicated(KEY).any():
        raise ValueError('종목-월 키 결측 또는 중복')
    return df


def build_base_panel(raw, proc, loader):
    paths = {
        name: raw / f'test_2026__{suffix}.csv'
        for suffix, name in WIDE.items()
    }
    missing = [path for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            '2026년 배포 CSV 누락:\n' + '\n'.join(f' - {path}' for path in missing)
        )
    wide = {name: read_csv(path) for name, path in paths.items()}
    loader.check_data_structure(wide)
    base = normalize(loader.convert_to_long(wide))
    base = base.sort_values(KEY).reset_index(drop=True)
    base.to_csv(proc / 'test_long_2026.csv', index=False, encoding='utf-8-sig')
    base.to_parquet(proc / 'test_panel_2026.parquet', index=False)
    return base


def dataset_2026_pipeline(raw_dir=None, proc_dir=None, drive_url=None):
    loader = importlib.import_module('01_load_clean')
    f = importlib.import_module('02_features')
    news = importlib.import_module('03_join_news')
    raw = Path(raw_dir) if raw_dir else RAW
    proc = Path(proc_dir) if proc_dir else PROC
    raw.mkdir(parents=True, exist_ok=True)
    proc.mkdir(parents=True, exist_ok=True)
    work = proc / 'intermediate_2026'
    work.mkdir(exist_ok=True)
    drive_url = drive_url or DRIVE_URL
    if drive_url:
        import gdown
        gdown.download_folder(url=drive_url, output=str(raw), quiet=False)
    base = build_base_panel(raw, proc, loader)
    months = set(base['Month'])
    expected = set(pd.date_range(RAW_START, RAW_END, freq='MS'))
    if not expected <= months:
        raise ValueError(f'배포 데이터 누락 월: {sorted(expected - months)}')
    base = base.loc[base.Month.between(RAW_START, RAW_END)].copy()
    return_months = set(base.loc[base.adjusted_monthly_return.notna(), 'Month'])
    if not expected <= return_months:
        raise ValueError(f'유효한 조정 수익률이 없는 월: {sorted(expected - return_months)}')
    # 외부 데이터 결합: 기존 함수 및 순서 유지
    df = f.join_investor_data(base, read_csv(proc / 'monthly_investor_kospi_2026_01_2026_07.csv')).rename(columns={'개인':'retail', '외국인':'foreign'})
    df = f.join_risk_free_rate(df, read_csv(proc / 'RiskFree_Rate_CD91_2026.csv'))
    df = f.join_pbr(df, read_csv(proc / 'pbr_2026.csv'))
    df = f.join_trading_data(df, read_csv(proc / 'monthly_trading_2026_01_2026_07.csv'), output_path=work / 'joined.csv')
    df = normalize(df)
    # 02의 join_pbr는 outer join이라 PBR 자료에만 있는 종목·월도 붙는다 (02 build_features는 정리 단계에서 걸러진다).
    # 여기서는 배포 데이터에 있는 종목·월만 남긴다 (= 왼쪽 결합).
    df = df.merge(base[KEY], on=KEY, how='inner')
    if len(df) != len(base):
        raise ValueError('외부 데이터 결합 후 행 수 변경')
    history = normalize(read_csv(proc / 'test_investor_riskfree_pbr_trading.csv'))
    history = history.loc[history.Month.between('2022-01-01', '2025-12-01')]
    if START not in set(history.Month):
        raise ValueError('과거 데이터에 2025년 12월이 없습니다.')
    if set(history.columns) != set(df.columns):
        raise ValueError(f'과거/신규 원천 스키마 불일치: {set(history.columns) ^ set(df.columns)}')
    df = normalize(pd.concat([history, df], ignore_index=True)).sort_values(KEY).reset_index(drop=True)
    df = f.add_investor_flow_ratios(df)
    df.to_csv(work / 'combined.csv', index=False, encoding='utf-8-sig')
    # 02 build_features(train·test)와 같은 파라미터. 고유변동성은 동결 학습 데이터와 같은 계산
    # (초과수익률, 최소 12개월, ddof=1)을 명시한다: 02 함수 기본값(원수익률, ddof=2)으로 두면 값이 달라진다.
    stages = [
        ('combined.csv', 'mmt.csv', f.calculate_momentum, 'base_df', 'output_path', {'min_months':8}),
        ('mmt.csv', 'vol.csv', f.calculate_volatility_12m, 'base_df', 'save_path', {'min_obs':9}),
        ('vol.csv', 'shares.csv', f.calculate_shares_outstanding_growth, 'df', 'save_path', {'max_fill_months':3}),
        ('shares.csv', 'beta.csv', f.calculate_market_beta_24m, 'input_df', 'output_file', {'window':24,'min_periods':12}),
        ('beta.csv', 'ivol.csv', f.calculate_idiosyncratic_volatility_24m, 'input_df', 'output_file', {'window':24,'min_periods':12,'excess_return':True,'ddof':1}),
        ('ivol.csv', 'mom6.csv', f.calculate_momentum_6m, 'base_df', 'output_path', {'min_months':4}),
    ]
    for source, dest, func, input_arg, output_arg, kwargs in stages:
        func(**{input_arg:read_csv(work / source), output_arg:work / dest}, **kwargs)
    df = f.calculate_turnover(read_csv(work / 'mom6.csv'))
    df = f.calculate_volume_surge(df, window=3)
    df = f.calculate_amihud_illiquidity(df, scale=1e9)
    df.to_csv(work / 'trading_fts.csv', index=False, encoding='utf-8-sig')
    df = f.calculate_target(read_csv(work / 'trading_fts.csv'), save_path=work / 'all_fts.csv')
    # shift(-1)이 누락 월을 건너뛰는 경우 target을 결측 처리
    df = normalize(df).sort_values(['Stock_Code','Month'])
    month = df.Month.dt.to_period('M')
    next_month = month.groupby(df.Stock_Code).shift(-1)
    df['target'] = df.target.where(next_month.eq(month + 1))
    df = df.loc[df.Month <= END].sort_values(KEY).reset_index(drop=True)
    # 기존 cleaning 함수의 고정 중간 경로 및 기본 인자 격리
    old_proc = f.PROC
    defaults = {}
    try:
        f.PROC = work
        for name in ('convert_bool_to_int','rename_imputation_flags','drop_columns'):
            func = getattr(f, name)
            defaults[name] = func.__defaults__
            func.__defaults__ = tuple(work / x.name if isinstance(x, Path) else x for x in func.__defaults__)
        cleaned = f.data_cleaning_pipeline(df, start_date=str(START.date()), save_path=proc / 'final_test_structured_data_2026.csv')
    finally:
        f.PROC = old_proc
        for name, value in defaults.items():
            getattr(f,name).__defaults__ = value
    if cleaned.empty:
        raise ValueError('target 결측 제거 후 평가 데이터가 없습니다.')
    structured_path = proc / 'test_features_2026.parquet'
    f.save_features(proc / 'final_test_structured_data_2026.csv', structured_path)
    structured = pd.read_parquet(structured_path)
    # 기존 뉴스 파일에 2026년 데이터가 포함되어 있으므로 별도 Concat 불필요
    # 03과 같은 표: config의 news_test (Quant/tables/목표가상향_변수_2022이후.csv)
    news_df = news.normalize_join_keys(
        read_csv(QUANT / cfg['news_test'])
    )
    # Feature 기준 월(2025.12~2026.05)의 뉴스만 사용
    news_month = pd.to_datetime(news_df['month'], format='mixed').dt.to_period('M')
    news_df = news_df.loc[news_month.between(START.to_period('M'), END.to_period('M'))].copy()
    if news_df.duplicated(['month','code']).any():
        raise ValueError('뉴스 데이터 종목-월 중복')
    result = news.fill_news_missing_values(news.merge_structured_news(structured, news_df))
    # 기존 최종 파일이 있으면 컬럼 구성 검증 및 순서 통일
    reference = proc / 'test_model_input_raw.parquet'
    if reference.exists():
        ref = pd.read_parquet(reference)
        if set(ref.columns) != set(result.columns):
            raise ValueError(f'기존 최종 스키마와 불일치: {set(ref.columns) ^ set(result.columns)}')
        result = result[ref.columns]
        diff = result.dtypes.astype(str) != ref.dtypes.astype(str)
        if diff.any():
            warnings.warn(f'기존 데이터와 dtype 차이: {list(diff[diff].index)}')
    actual_months = set(pd.to_datetime(result['month']).dt.to_period('M').dt.to_timestamp())
    feature_months = set(pd.date_range(START, END, freq='MS'))
    if actual_months != feature_months:
        raise ValueError(f'최종 Feature 기간 불일치: 누락={sorted(feature_months - actual_months)}, 추가={sorted(actual_months - feature_months)}')
    result.to_csv(proc / 'model_input_raw_2026.csv', index=False, encoding='utf-8')
    result.to_parquet(proc / 'model_input_raw_2026.parquet', index=False)
    print(result.groupby('month').size())
    print(f'최종 데이터 크기: {result.shape}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path)
    parser.add_argument('--proc-dir', type=Path)
    parser.add_argument('--drive-url', help='2026년 배포 CSV 6개가 있는 Google Drive 폴더 URL (DRIVE_URL보다 우선)')
    args = parser.parse_args()
    dataset_2026_pipeline(args.raw_dir, args.proc_dir, args.drive_url)


if __name__ == '__main__':
    main()
