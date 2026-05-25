import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from datetime import datetime
import io

# 페이지 설정 및 다크 테마 감성 시뮬레이션
st.set_page_config(
    page_title="1인 가구 고독사 예방 스마트 미터링 대시보드",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 기존 프로젝트의 고급 다크 모드(글래스모피즘) 느낌을 위한 커스텀 CSS
st.markdown("""
    <style>
    .main {
        background-color: #070a13;
        color: #f3f4f6;
    }
    div[data-testid="stSidebar"] {
        background-color: #0f1524;
    }
    .status-card {
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .status-normal {
        background-color: rgba(16, 185, 129, 0.15);
        border-color: #10b981;
    }
    .status-attention {
        background-color: rgba(245, 158, 11, 0.15);
        border-color: #f59e0b;
    }
    .status-danger {
        background-color: rgba(239, 68, 68, 0.15);
        border-color: #ef4444;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🛸 스마트 미터링 고독사 예방 안심 돌봄 통합 관제 시스템")
st.markdown("**AI 기반 다차원 유틸리티 분석(Isolation Forest) 및 룰 엔진 하이브리드 아키텍처**")
st.markdown("---")

# --- 사이드바 제어 패널 ---
st.sidebar.header("⚙️ 관제 파라미터 설정")

st.sidebar.subheader("💡 대기상태 임계값(Threshold)")
elec_th = st.sidebar.slider("전기 대기전력 임계값 (kWh)", 0.000, 0.200, 0.060, step=0.005, format="%.3f")
water_th = st.sidebar.slider("수도 최소유량 임계값 (L)", 0.0, 5.0, 0.1, step=0.1)
gas_th = st.sidebar.slider("가스 최소사용 임계값 (m³)", 0.000, 0.050, 0.020, step=0.005, format="%.3f")

st.sidebar.subheader("🤖 AI 모델 설정")
contamination = st.sidebar.slider("이상치 비율 (Contamination)", 0.01, 0.15, 0.05, step=0.01)

# --- [수정 완료] 에러가 전혀 없는 안전한 가상 데이터 생성 함수 ---
st.sidebar.subheader("📥 테스트용 샘플 데이터")
def get_sample_csv():
    # 120시간 범위 생성
    timestamps = pd.date_range(start="2026-05-01 00:00:00", periods=120, freq="h")
    
    # 판다스 인덱스로부터 시간(0~23)을 순수한 파이썬 리스트 정수형으로 강제 변환
    hours_list = [int(h) for h in timestamps.hour]
    hours_arr = np.array(hours_list, dtype=float)
    
    np.random.seed(42)
    # 1. 전기 사용량 패턴 생성 (순수 넘파이 연산으로 무결성 보장)
    elec = 0.05 + 0.4 * np.sin(hours_arr * np.pi / 12)**2 + np.random.normal(0, 0.02, 120)
    
    # 2. 수도 및 가스 배열 초기화
    water = np.zeros(120, dtype=float)
    gas = np.zeros(120, dtype=float) + 0.01
    
    # 주기적 활성 시간대 반영
    for i, h in enumerate(hours_list):
        if h in [7, 8, 19, 20]:
            water[i] = 20.0 + np.random.normal(0, 2)
        if h in [6, 7, 18, 21]:
            gas[i] = 0.15 + np.random.normal(0, 0.01)
            
    # 3. 마지막 30시간 고독사 의심 위험 패턴 덮어쓰기 (mutable 에러 완벽 해결)
    elec[-30:] = 0.04 + np.random.normal(0, 0.002, 30)
    water[-30:] = 0.0
    gas[-30:] = 0.01
    
    # 음수 값 clipping 방어 코드
    elec = np.clip(elec, 0, None)
    water = np.clip(water, 0, None)
    gas = np.clip(gas, 0, None)
    
    df_sample = pd.DataFrame({
        "Timestamp": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
        "Electricity_kWh": elec,
        "Water_L": water,
        "Gas_m3": gas
    })
    return df_sample.to_csv(index=False).encode('utf-8')

st.sidebar.download_button(
    label="📊 샘플 utility_usage.csv 다운로드",
    data=get_sample_csv(),
    file_name="utility_usage_sample.csv",
    mime="text/csv"
)

# --- 파일 업로드 및 분석 메인 화면 ---
uploaded_file = st.file_uploader("📂 스마트 미터링 검침 데이터(CSV)를 업로드하세요.", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    df = df.sort_values('Timestamp').reset_index(drop=True)
    
    # 1. 룰 엔진: 모든 유틸리티가 임계값 이하인 연속 무활동 시간 계산
    is_inactive = (
        (df['Electricity_kWh'] <= elec_th) & 
        (df['Water_L'] <= water_th) & 
        (df['Gas_m3'] <= gas_th)
    )
    
    inactivity_hours = []
    current_streak = 0
    for flag in is_inactive:
        if flag:
            current_streak += 1
        else:
            current_streak = 0
        inactivity_hours.append(current_streak)
    df['Inactivity_Hours'] = inactivity_hours
    
    # 2. 머신러닝 엔진: Isolation Forest를 이용한 비지도학습 패턴 분석
    features = ['Electricity_kWh', 'Water_L', 'Gas_m3']
    
    try:
        ml_df = df[features].copy()
        for col in features:
            ml_df[col] = pd.to_numeric(ml_df[col], errors='coerce')
        ml_df = ml_df.fillna(0)
        
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(ml_df)
        
        model = IsolationForest(contamination=contamination, random_state=42)
        df['Anomaly_Score'] = model.fit_predict(scaled_features)
        df['Is_Anomaly'] = df['Anomaly_Score'].map({1: 0, -1: 1})
        
    except Exception as e:
        st.error(f"데이터 전처리 혹은 ML 학습 중 에러가 발생했습니다: {e}")
        st.stop()
    
    # 최신 시점 상태 추출 및 위험 등급 판정
    latest_row = df.iloc[-1]
    latest_inact = latest_row['Inactivity_Hours']
    latest_anomaly = latest_row['Is_Anomaly']
    
    status_class = "status-normal"
    status_text = "💚 Normal (정상 활동 상태)"
    status_desc = f"대상 가구의 활발한 일상 유틸리티 패턴이 유지되고 있습니다. (연속 무활동: {latest_inact}시간)"
    
    if latest_inact >= 36 or (latest_inact >= 24 and latest_anomaly == 1):
        status_class = "status-danger"
        status_text = "🚨 Danger (고독사 긴급 위험 단계)"
        status_desc = f"비상 상황! 유틸리티 무활동 상태가 장기화되고 AI가 복합 이상 패턴을 확정했습니다. 즉시 현장 확인이 필요합니다! (연속 무활동: {latest_inact}시간)"
    elif latest_inact >= 12 or latest_anomaly == 1:
        status_class = "status-attention"
        status_text = "🔍 Attention (관제 집중 관찰 및 주의 단계)"
        status_desc = f"생활 패턴의 미세한 왜곡이 발견되었거나 무활동 기록이 시작되었습니다. 주의 깊은 모니터링을 요합니다. (연속 무활동: {latest_inact}시간)"

    # 관제 상태 최상단 카드 출력
    st.markdown(f'<div class="status-card {status_class}"><h2>{status_text}</h2><p style="font-size:1.15rem; margin:0;">{status_desc}</p></div>', unsafe_allow_html=True)
    
    # 주요 메트릭 그리드 배치
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("현재 전기 사용량", f"{latest_row['Electricity_kWh']:.3f} kWh")
    with col2:
        st.metric("현재 수도 사용량", f"{latest_row['Water_L']:.1f} L")
    with col3:
        st.metric("현재 가스 사용량", f"{latest_row['Gas_m3']:.3f} m³")
    with col4:
        st.metric("연속 무활동 시간", f"{latest_inact} 시간", delta=f"+{latest_inact}h" if latest_inact > 0 else "0h", delta_color="inverse")
        
    st.markdown("---")
    
    # --- 반응형 시각화 탭 구현 ---
    st.subheader("📈 실시간 유틸리티 추이 및 위험 분포 모니터링")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["종합 트렌드", "전기 (kWh)", "수도 (L)", "가스 (m³)", "연속 무활동 시간"])
    
    with tab1:
        st.write("모든 유틸리티 사용량 지표의 전체 타임라인 변화 흐름")
        st.line_chart(df.set_index('Timestamp')[features])
    with tab2:
        st.write("시간별 전기 검침량 추이")
        st.line_chart(df.set_index('Timestamp')['Electricity_kWh'])
    with tab3:
        st.write("시간별 수도 검침량 추이")
        st.line_chart(df.set_index('Timestamp')['Water_L'])
    with tab4:
        st.write("시간별 가스 검침량 추이")
        st.line_chart(df.set_index('Timestamp')['Gas_m3'])
    with tab5:
        st.write("룰 엔진 연동 실시간 무활동 누적 추이")
        st.bar_chart(df.set_index('Timestamp')['Inactivity_Hours'])

    # --- 시뮬레이션 경고 콘솔 창 ---
    st.markdown("---")
    st.subheader("🖥️ 안심 돌봄 가상 서비스 경고 통신 현황 (Console Log)")
    
    logs = []
    last_status = "Normal (정상)"
    
    for idx, row in df.iterrows():
        inact = row['Inactivity_Hours']
        anom = row['Is_Anomaly']
        t_str = row['Timestamp'].strftime('%Y-%m-%d %H:%M')
        
        if inact >= 36 or (inact >= 24 and anom == 1):
            if last_status != "Danger":
                logs.append(f"🔴 [{t_str}] [위험 발령] 수신처: 119 소방재난본부 및 긴급 연락망 연계 발송")
                logs.append(f"   ↳ 메시지: 대상 가구 연속 무활동 {inact}시간 돌입 및 이상치 패턴 확정! 신속한 현장 구조 출동이 필요합니다.")
                last_status = "Danger"
        elif inact >= 12 or anom == 1:
            if last_status != "Attention" and last_status != "Danger":
                logs.append(f"🟡 [{t_str}] [주의 발령] 수신처: 지자체 취약계층 안심 돌봄 관제 대장 자동 등록")
                logs.append(f"   ↳ 메시지: 유틸리티 사용량 미세 균열 감지 및 연속 무활동 {inact}시간 돌입. 집중 모니터링 체계 가동.")
                last_status = "Attention"
        else:
            if last_status != "Normal (정상)":
                logs.append(f"🟢 [{t_str}] [정상 복원] 생활 유틸리티 동적 반응 검출 (이상 경보 자동 해제)")
                last_status = "Normal (정상)"
                
    if logs:
        for log in logs[-15:]:
            st.code(log)
    else:
        st.info("현재 활성화된 특이사항 경고 통신 로그가 없습니다. 정상 작동 중입니다.")

else:
    st.info("💡 왼쪽 사이드바에서 샘플 CSV 데이터를 다운로드하거나, 준비된 스마트 미터링 데이터를 업로드하여 관제를 시작해 주세요.")