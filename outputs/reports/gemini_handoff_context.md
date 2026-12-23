# DRAM MIM 차세대 Ultra High-κ 물질 발굴 세션 — Gemini 컨텍스트 인계 문서

> **Gemini에게 전달하는 지시사항 (System / Handoff Instruction)**
> - 이 문서는 이전 엔지니어링 세션에서 **실제 공개 DB, ML 앙상블, 물리 모델, CHGNet MLFF 계산**을 구동해 얻은 검증 결과와, **LLM 추론 기반 재평가 및 닫힌 루프(Closed-Loop) 검증** 내용을 정리한 단일 진실 공급원(Single Source of Truth)입니다.
> - 사용자는 한국어로 대화를 이어가길 원합니다. **반도체 소자 물리·유전체 결함화학·ALD 공정 전문 연구원** 관점으로 간결하고 정확하게 답변하세요.
> - 아래에 기록된 수치와 한계점을 절대 과장하거나 임의로 변경하지 마세요. 계산되지 않은 물성(예: HSE06 밴드갭, 하전 결함 $V_O^{2+}$, 실제 박막 누설 측정값)은 "미계산 / 후속 검증 필요"로 명확히 구분하세요.

---

## 1. 프로젝트 개요 및 실행 환경
- **목표**: DRAM MIM (Metal–Insulator–Metal) 커패시터용 차세대 Ultra High-κ 유전체 물질 발굴 시스템 구현 및 실제 구동
- **로컬 저장소**: `/home/antigravity/sangqkim/antigravity` (GitHub: `sangqkim/antigravity`, 로컬 작업 상태)
- **실행 환경**: Linux VM, Python `3.12.16`, `uv` 가상환경(`.venv`), 4 CPU / 15 GB RAM (GPU 없음)
- **실제 사용한 공개 DB** (API 키 불필요):
  1. **NIST JARVIS-DFT 3D (`2025-09-24`)** — `jdft_3d-9-24-2025.json.zip` (47 MB), **93,902개** 무기 3D 결정 구조 (산화물 25,194개)
  2. **NIST JARVIS-DFT 3D (`2022-12-12`)** — `jdft_3d-12-12-2022.json.zip` (39 MB), **75,993개** 검증 `ehull` 참조 병합용
  3. **Materials Project Matbench (`matbench_dielectric`)** — `matbench_dielectric.json.gz` (3.5 MB), **4,764개** 굴절률 `n` ($\varepsilon_\infty = n^2$, 산화물 2,259개)
- **실제 사용한 핵심 툴/버전**:
  - `chgnet==0.4.2` (사전학습 가중치 `CHGNet v0.3.0`, 412,525 params, MPtrj 학습) + `torch==2.16.0+cpu`
  - `ase==3.30.0`, `pymatgen==2026.10.24`, `spglib==2.8.0` (`FrechetCellFilter`, `BFGS`, `ZSLGenerator`, `SlabGenerator`, `CifWriter`)
  - `lightgbm==4.7.0`, `scikit-learn==1.10.0` (`ExtraTreesRegressor`, `HistGradientBoostingRegressor`, `GroupKFold`), `joblib==1.6.0`
  - `numpy==2.5.5`, `scipy==1.18.1`, `pandas==3.1.2`, `pyarrow==27.0.0`, `matplotlib==3.11.2`
- **미사용 툴**: DFT 코드(VASP, QE 등), 타 MLFF(MACE/MatterSim/SevenNet/Orb), 유료/API 키 DB(`mp_api`, ICSD)

### 데이터 품질 감사(Data Quality Audit)에서 교정한 오류
1. **JARVIS 2025 `ehull` 오프셋 버그**: 2025 스냅샷의 `ehull` 필드가 안정상에서도 1.38~3.72 eV/atom으로 비정상 출력됨(`SiO₂=1.385`, `Al₂O₃=1.596`, `HfO₂=1.778`, `Ta₂O₅=3.719`). → **`2022-12-12` 스냅샷의 검증된 `ehull`** (`SiO₂=0.0`, `Al₂O₃=0.0`, `ZrO₂=0.0031`, `HfO₂=0.0`, `SrTiO₃=0.0`, `Ta₂O₅=0.0`, `KTaO₃=0.0`)으로 교차 병합.
2. **미수렴 DFPT 이상치 제거**: 예) `LuTaO₄` (`JVASP-4492`, `eg_mbj=5.36 eV` 절연체임에도 `dfpt_elec=275.6`). → `1 < dfpt_total <= 500`, `1 <= dfpt_elec <= 30`, `dfpt_elec / eps_opt ∈ [0.35, 2.5]` 등 물리 일관성 필터 적용.

---

## 2. 다중 물성 ML 앙상블 모델 성능 (5-Fold GroupKFold)
앙상블 구성: `0.50 * LightGBM + 0.25 * ExtraTrees + 0.25 * HistGBR`

| 모델 | 타깃 | `n` | CV 방식 | $\log_{10} R^2$ / raw $R^2$ | Spearman $\rho$ | MAE | 비고 |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| `eg_mbj_dft` | mBJ 밴드갭 보정 [eV] | 8,951 | `reduced_formula` | **0.957** (raw) | **0.970** | **0.292 eV** | 산화물 부분집합 MAE = `0.284 eV`, $R^2=0.958$ |
| `eps_total_dft` | DFPT 총 유전율 | 3,885 | `reduced_formula` | **0.625** (log₁₀) | **0.839** | **0.119** (log₁₀) | 산화물 $\rho=0.837$; 선형 $R^2=0.251$ |
| `eps_ion_dft` | DFPT 이온 유전율 | 3,885 | `reduced_formula` | **0.641** (log₁₀) | **0.829** | **0.177** (log₁₀) | 산화물 $\log_{10} R^2=0.574$, $\rho=0.798$ |
| `eps_ion_dft_chemsys_cv` | DFPT 이온 유전율 | 3,885 | `chemical_system` (OOD) | **0.620** (log₁₀) | **0.816** | **0.182** (log₁₀) | 미지 화학계에서도 성능 하락 최소 |
| `eps_ion_comp` | 이온 유전율 (Zero-DFT) | 3,885 | `reduced_formula` | **0.613** (log₁₀) | **0.813** | **0.187** (log₁₀) | 도핑 역설계용 |
| `eg_mbj_comp` | mBJ 밴드갭 (Zero-DFT) | 8,951 | `reduced_formula` | **0.765** (raw) | **0.862** | **0.829 eV** | 도핑 역설계용 |
| `eps_elec_comp` | 전자 유전율 (Zero-DFT) | 11,593 | `reduced_formula` | **0.695** (log₁₀) | **0.889** | **0.076** (log₁₀) | 도핑 역설계용 |

- **주의**: 유전율은 강유전/소프트모드 우측 꼬리($\kappa > 150$)로 인해 선형 공간 $R^2$가 낮음(`0.18~0.25`). 따라서 ML은 **순위 선별($\rho \approx 0.83\text{--}0.84$)**용으로 사용하고 DFPT 원본값·MLFF 포논과 결합함.

---

## 3. 물리 모델 및 방법 A (계산 기반 스크리닝) 결과
- **자체 물리 모델** (`src/physics_models.py`):
  - **밴드 정렬**: Butler–Ginley 기하평균 Mulliken 전기음성도 + Mönch 유전 차폐 핀닝 계수 $S = 1 / [1 + 0.1(\varepsilon_\infty - 1)^2]$
  - **전극 라이브러리**: `TiN`(4.50 eV), `W`(4.55 eV), `Mo`(4.60 eV), `Ru`(4.70 eV), `RuO₂`(5.10 eV)
  - **누설전류 모델 (이상적 무결함 결정)**: Schottky 방출(광학 $\varepsilon_\infty$ 이미지 힘 보정) + Fowler–Nordheim + Direct WKB 사다리꼴 터널링 (`V_op=0.8 V`, `J <= 1e-7 A/cm²`, 300 K 및 358.15 K / 85°C)
- **벤치마크 기준 계산값 (`RuO₂` 최적, 이상적 무결함 하한)**:
  - `SiO₂`($\kappa=3.9, E_g=9.0$): `2.445 nm` | `Al₂O₃`($9, 8.8$): `1.038 nm` | `m/t-HfO₂`($25, 5.6$): `0.490 nm` | `Ta₂O₅`($25, 4.4$): `0.583 nm` | `t-ZrO₂`($38, 5.4$): `0.328 nm` | `r-TiO₂`($110, 3.05$): `0.161 nm` | `SrTiO₃`($95, 3.25$): `0.174 nm`
- **스크리닝 규모**:
  - 정제 대상 34,962종 → 절연체 물리평가(`k>=18, Eg>=1.8`) **2,673종** → **Tier-A Fab-Clean 139종** (`k>=35, Eg>=2.5, Ehull<=0.10, EOT<=1.2`, 독성·방사성·모바일이온·귀금속·강자성 배제) → **DFPT 검증 48종**, **Ultra High-κ(`k>=50, EOT<=0.65`) 30종**
- **조합 도핑 역설계 (Zero-DFT, 564종, delta-calibrated)**:
  - `HfO₂:Sr(50%)` (= **`SrHfO₃`**, $\kappa_{\text{est}}=84.0, E_g=5.42\text{ eV}, \Delta\text{EOT}=-0.296\text{ nm}$) 자발적 재발굴
  - `Ta₂O₅:Ti/Al/Zr/Hf/Y (15~50%)` 고용체 시리즈가 `ΔEOT = -0.10 ~ -0.22 nm` 개선
- **CHGNet MLFF 20종 검증 결과 (기준 4 + DFPT 5 + 신규 ML 11 → 15/20 `STABLE`, 1종 경계, 4종 불안정)**:
  - **주요 `STABLE` 후보**:
    - `Sr₂HfO₄` (`JVASP-46005`, `I4/mmm`): DFPT $\kappa=72.6$, mBJ $E_g=5.14\text{ eV}$, $E_{\text{hull}}=0.029$, `Ru` EOT=0.085 nm, $K_0=131.5$ (DFT `131.6 GPa`!), $\omega_{\min}=+30.8\text{ cm}^{-1}$
    - `HfTaNO₃` (`JVASP-133145`, `P2₁`): ML $\kappa=77.3$, mBJ $E_g=4.01\text{ eV}$, $E_{\text{hull}}=0.053$, `RuO₂` EOT=0.196 nm, $K_0=228.3$ (DFT `237.4`), $\omega_{\min}=+91.9\text{ cm}^{-1}$
    - `Sr₂TaGaO₆` (`JVASP-10974`, `I4/m`): ML $\kappa=44.0$, ML-mBJ $E_g=5.39$, $E_{\text{hull}}=0.000$, $K_0=171.3$ (DFT `170.2`), $\omega_{\min}=+39.1\text{ cm}^{-1}$
    - `Ba₂YTaO₆` (`JVASP-10971`, `I4/m`): ML $\kappa=45.9$, ML-mBJ $E_g=4.66$, $E_{\text{hull}}=0.000$, $K_0=141.8$ (DFT `142.3`), $\omega_{\min}=+56.5\text{ cm}^{-1}$
    - `Sr₂HfTiO₆` (`JVASP-106738`, `C2/m`): ML $\kappa=44.8$, mBJ $E_g=3.38$, $K_0=165.7$, $\omega_{\min}=+59.1\text{ cm}^{-1}$
    - `NdTaO₄` (`JVASP-9388`, `P2/c`): ML $\kappa=35.4$, mBJ $E_g=5.26$, $E_{\text{hull}}=0.000$, $K_0=183.5$ (DFT `155.9`), $\omega_{\min}=+86.2\text{ cm}^{-1}$
    - `TaNO` (`JVASP-9582`, `P2₁/c`): ML $\kappa=46.3$, mBJ $E_g=3.04$, $K_0=252.4$ (DFT `280.0`), $\omega_{\min}=+88.5\text{ cm}^{-1}$
    - `BiF₃` (`JVASP-30046`, `P6₃/mmc`): DFPT $\kappa=155.2$, mBJ $E_g=6.63$, $K_0=121.7$, $\omega_{\min}=+27.5\text{ cm}^{-1}$
  - **포착된 불안정/한계**: `SrHfO₃`(`Pm-3m`, DFPT $\kappa=294.8$) → $\omega_{\min}=-40.3\text{ cm}^{-1}$ 소프트모드 불안정; `SrTiO₃`(`I4/mcm`) `-59.1`; `BiOF` `-77.7`; `Bi₂O₃` `-126.1`; `BaSrHf₂O₆` `-34.6` (경계); 층상계 `NbO₂F`(`ΔV=+9.46%`, `Fmax=0.1185`) 및 `SbPO₄`(`ΔV=+9.40%`)는 PBE-vdW 과팽창 한계 노출.

---

## 4. 방법 B (LLM 추론 기반 재평가) 및 방법 A vs B 비교
계산 기반(Bottom-Up, 단일 벌크, 무결함 누설)의 맹점인 **고대칭 소프트모드 착시, 계면 Dead-Layer($\text{EOT}_i$), $V_O$/$\text{Ti}^{3+}$ 결함 전도, 다원소 ALD 난이도**를 반영해 `전극 / 유전체 / 전극` 스택 단위로 재추천:

- **단기 (Horizon 1)**:
  1. `TiN (Mo/Ru) / Y·La-doped HZO 나노라미네이트 / TiN (Ru)` — MPB 상경계, 양산 인프라 호환
  2. `MoO₂ (RuO₂) / r-ATO (<4 nm) + t-HfO₂ (~2 nm) / Ru (TiN)` — 국소 에피택시($\text{EOT}_i \approx 0.1\text{ nm}$) + `t-HfO₂` 유도
- **중기 (Horizon 2)**:
  3. **`MoO₂(Sn) (RuO₂) / Mg-doped Rutile TiO₂ (MTO, 1~5%) / Ru (RuO₂)`** — `Mg²⁺`가 `Al³⁺` 대비 2배 전하 보상 (2026 *J. Mater. Chem. C* 보고: `MTO` EOT `0.37 nm`, $\kappa=98$ vs `ATO` `0.43 nm`, $\kappa=89$ vs undoped `TiO₂` `0.53 nm`, $\kappa=127$)
  4. `SRO (RuO₂) / Sr₁₊δ(Ti,Zr/Hf)O₃ / Ru` — 등방성 입방 구조 + `Zr/Hf` 치환으로 `Ti³⁺` 환원 억제
- **차세대 돌파구 (Horizon 3)**:
  5. **`Ru (RuO₂) / Sr₂HfO₄ (I4/mmm) / Ru`** — 계산+추론 **종합 1순위** (`Hf⁴⁺`라 `Ti³⁺` 없음, $E_g \approx 5.1\text{--}5.5\text{ eV}$, $\kappa \approx 73$, 2-양이온 ALD 현실성; 단, `SrO`층 흡습·이방성 주의)
  6. **`RuO₂ (MoO₂) / MgTa₂O₆ (P4₂/mnm, Trirutile) / Ru`** — 숨은 다크호스 (`Zn` 휘발·`Sr/Ba` 흡습·`F/Bi/H` 오염 없음, `Ta⁵⁺` $d^0$ $E_g \approx 4.1\text{ eV}$, 루틸 정합 가능)
  7. **`Ru (TiN) / HfTaNO₃ / Ru (TiN)`** — 장기 와일드카드 (`N³⁻` 결합 강성·산소 확산 차단; `N`/`H` 트랩 주의)
  8. `SrHfO₃ (Pnma상)` — `Pm-3m`은 폐기, 사방정 상만 `HfO₂–STO` 가교 후보로 유지
- **방법 B 제외/하향**: 수산화물(`Y(HO)₃`, `HoHO₂`, `YHO₂`), 강흡습·85°C FAIL(`BaSrO₂`), 불화물·Bi계(`BiF₃`, `SbOF`, `NbO₂F`, `Bi₂OF₄`), `Zn` 휘발(`Ta₂ZnO₆`), 4~5원소 ALD 난이도(`SrLaMgTaO₆`, `BaSrHf₂O₆` 등).

---

## 5. Top 4 닫힌 루프(Closed-Loop) CHGNet 검증 결과 (`250.7s`)

### (A) `MgTa₂O₆` 벌크 동적 안정성 보완
- **`MgTa₂O₆` (`JVASP-10533`, `P4₂/mnm`)**: CHGNet **$K_0 = 215.3\text{ GPa}$**, **$\omega_{\min} = +48.9\text{ cm}^{-1}$ [`STABLE`]**
- (`r-TiO₂`는 `JVASP-146946` 12원자 `P4₂/mnm` 셀이 표준 루틸 `a=4.645, c=2.973 Å`, `Ti–O=1.977 Å`로 이완되었고, $\omega_{\min}=-138.5\text{ cm}^{-1}$ 소프트모드가 관측됨.)

### (B) 초격자 중성 산소 공공($V_O^0$) 형성 에너지 [eV]
산소 화학퍼텐셜: `O₂` = `-4.819 eV/O`, `RuO₂/Ru` = `-7.149 eV/O` ($\Delta=-2.330$), `MoO₂/Mo` = `-7.933 eV/O` ($\Delta=-3.114$)

| 물질 (초격자) | 자리 | `O₂` 한계 | `RuO₂/Ru` 버퍼 | `MoO₂/Mo` 버퍼 | RMSD [Å] |
| --- | --- | ---: | ---: | ---: | ---: |
| `Sr₂HfO₄` (56원자) | 평면 `Hf₂` | **+7.378** | **+5.048** | **+4.263** | 0.232 |
| `Sr₂HfO₄` (56원자) | 정점 `Hf₁-Sr₁` | **+6.727** | **+4.397** | **+3.613** | 0.157 |
| `HfTaNO₃` (48원자) | `Hf₁-Ta₂` | +5.788 | +3.458 | +2.674 | 0.091 |
| `HfTaNO₃` (48원자) | `Hf₂-Ta₁` | +5.666 | +3.336 | +2.552 | 0.103 |
| `MgTa₂O₆` (72원자) | `Mg₁-Ta₂` | +4.671 | +2.341 | +1.557 | 0.100 |
| `r-TiO₂` (72원자) | `Ti₃` | +3.742 | +1.412 | **+0.628** | 0.098 |

*(추가: `HfTaNO₃` 질소 공공 `V_N` 단순 해리 에너지 `ΔE_raw = +11.779 eV`)*
- `RuO₂/Ru → MoO₂/Mo` 버퍼 전환 시 모든 물질 $E_f(V_O)$가 **-0.78 eV** 하락. `r-TiO₂`는 `MoO₂/Mo` 조건에서 `+0.63 eV`까지 낮아져 `Mg`/`Al` 보상이 필수.

### (C) `r-TiO₂` (`2×2×3`, 72원자) `Mg²⁺` vs `Al³⁺` 전하 중성 결함 보상 ($\mu_O$ 완전 소거)
- `MgO → [Mg_Ti'' + V_O••]^0 + TiO₂` (`4.2 at% Mg`)
- `Al₂O₃ → [2Al_Ti' + V_O••]^0 + 2TiO₂` (`8.3 at% Al`)

| 복합체 | $E_{\text{rxn}} / V_O$ | $E_{\text{rxn}}$ / 도펀트 | M–O 결합 (기준 `Ti–O=1.977 Å`) | RMSD [Å] |
| --- | ---: | ---: | ---: | ---: |
| `Mg-NN` | **+0.726 eV** | +0.726 eV | 2.026 Å (`+2.5%`) | **0.097** |
| `Mg-far` | +0.784 eV | +0.784 eV | 2.071 Å | 0.100 |
| `2Al-NN` | +1.234 eV | +0.617 eV | 1.891 Å (`-4.4%`) | 0.117 |
| `2Al-far` | +1.197 eV | **+0.598 eV** | 1.917 Å | 0.109 |

- **$V_O$ 포획 결합 에너지($E_{\text{far}}-E_{\text{NN}}$)**: `Mg = +0.058 eV` (인력/포획), `Al = -0.037 eV` (약한 반발).
- **요약**: `Mg`가 $V_O$당 보상 에너지 **40% 절감**, $V_O$ 포획 우수, 격자 왜곡(`RMSD`) **17% 감소**. 단, **도펀트 1개당** 용해 에너지 자체는 `Al`(`+0.60 eV`)이 `Mg`(`+0.73 eV`)보다 소폭 낮음.

### (D) Zur–McGill (`ZSLGenerator`) 계면 격자 부정합 주요 결과
- **`MgTa₂O₆ (001) // MoO₂ (100)`**: 변형률 **0.83%**, CSL **45.6 Å²**, $\Delta\theta=0.00^\circ$ (최소 CSL!)
- **`MgTa₂O₆ (001) // TiN (100)`**: 변형률 **0.56%**, CSL **45.6 Å²**, $\Delta\theta=0.00^\circ$
- **`MgTa₂O₆ (001) // Mo (100)`**: `0.45%` (`91.2 Å²`), `Ru (001)`: `0.52%` (`91.2 Å²`), `SnO₂ (100)`: `1.41%` (`45.6 Å²`)
- **`r-TiO₂ (001) // MoO₂ (110)`**: **0.44%**, CSL `86.3 Å²` (`TiN`: `0.79%`, `RuO₂`: `1.65%`)
- **`Sr₂HfO₄ (100) // Ru (100)`**: **0.49%**, CSL `105.6 Å²`, $\Delta\theta=0.00^\circ$ (`TiN`: `0.34%` / `152 Å²`, `MoO₂`: `1.39%` / `85 Å²`)
- **`HfTaNO₃ (100) // Ru (100)`**: **0.44%**, CSL `81.8 Å²` (`SnO₂`: `0.10%` / `156 Å²`, `Mo`: `0.18%` / `130 Å²`, `RuO₂`: `2.85%` / `54 Å²`)

---

## 6. 핵심 한계 및 후속 권장 과제
1. `EOT_min`은 이상적 무결함 하한값(실제 박막 계면 Dead-Layer·TAT 포함 시 ~`+0.20~0.30 nm` 추가).
2. `CHGNet`은 중성 원자 기반 MLFF이므로 페르미 준위($E_F$) 의존 하전 결함($V_O^{2+}$, $\text{Mg}_{\text{Ti}}''$) 및 밴드 오프셋은 후속 **HSE06 / PBE+U DFT** 계산 필수.
3. 단사정 `MoO₂` (`JVASP-177920`)는 CHGNet PBE 이완 시 `c`축이 `5.62 → 6.46 Å`로 팽창해 변형률 오차 포함.
4. `MgTiO₃` / `Al₂TiO₅` 등 이차상 경쟁 및 `Sr₂HfO₄`의 `SrO`층 수분 캡핑·면내/면외 $\kappa$ 이방성 검토 필요.
5. **최종 후속 DFT / 실험 추천 우선순위**: **① `Sr₂HfO₄ / Ru` → ② `MgTa₂O₆ / MoO₂(TiN)` → ③ `MTO / MoO₂` → ④ `HfTaNO₃ / Ru`**.

---

## 7. 이어서 대화할 때 바로 물어볼 수 있는 질문 예시
- "위 닫힌 루프 결과를 바탕으로 `Sr₂HfO₄`와 `MgTa₂O₆` 중 실제 1c/0a DRAM 팹 양산 도입에 더 적합한 쪽을 ALD 전구체·열예산·식각 관점에서 비교해줘."
- "`MgTa₂O₆ (001) // TiN (100)` 계면의 산소 스캐빈징(TiOₓNᵧ 형성) 가능성과 방지용 버퍼층 설계안을 제안해줘."
- "이 결과를 경영진/연구 리더십 보고용 1페이지 요약 슬라이드 구성안으로 정리해줘."
- "다음 단계 VASP/HSE06 검증을 위한 정확한 계산 프로토콜(k-mesh, supercell, correction, slab thickness)을 설계해줘."

---

## 8. v2 전체 4단계 닫힌 루프(Closed-Loop) 재실행 결과 (`src/v2_closed_loop.py`, `365.4s`)

### (A) Stage 1 계산 레이더 Funnel (v1 맹점 수정)
- 원본 JARVIS-DFT 3D **93,902** → 절연체 평가 **1,864** → v1 Tier-A **139** → `−H(수산화물)` **136** → `−할로겐(F/Cl/Br/I)` **119** → `−Bi/Sb/Zn` **82** → `+네트워크 형성제` **79** → `85°C 누설 통과` **79** → **v2 Tier-A1 (`≤2` 양이온, ALD-Ready) 61종**
- **신규 자동 편입 Tier-A1 다크호스**: **`NdTaO₄` (`JVASP-9388`, `P2/c`)** (`E_hull=0.000`, `ML κ=35.4`, `mBJ E_g=5.26 eV`, `EOT_eff=0.410 nm`)

### (B) Stage 2 5-Gate Reasoning 재랭킹 상위권
- `HfO₂(P4₂/nmc)` `94.8` → **`Sr₂HfO₄` `93.1`** → **`NdTaO₄` `92.9`** → `SmTaO₄` `87.5` → `HfZrO₄` `86.9` → **`HfTaNO₃` `85.6`** → `YTaO₄` `85.6` → `ScTaO₄` `85.5` → **`MgTa₂O₆` `85.1`**

### (C) Stage 3 정밀 CHGNet 검증 (v1 한계 보완)
1. **`SrHfO₃` 다형 구제(Polymorph Rescue) 직접 입증**: `Pm-3m`(`JVASP-8061`, `-9.0629 eV/at`, `ω_min=-40.3 cm⁻¹ UNSTABLE`) vs **`Pnma`(`JVASP-19043`, `-9.0911 eV/at`, `-28.3 meV/at` 더 안정, `K₀=162.3 GPa`, `ω_min=+65.0 cm⁻¹ STABLE`)**. 초격자 `E_f(V_O⁰)` = `+7.25`(`O₂`) / `+4.92`(`RuO₂/Ru`) / `+4.13`(`MoO₂(r)/Mo`) eV (`RMSD=0.078 Å`).
2. **`NdTaO₄` 신규 검증**: `K₀=183.5 GPa`, `ω_min=+86.2 cm⁻¹ [STABLE]`, `E_f(V_O⁰)` = `+6.98`(`O₂`) / **`+4.65`(`RuO₂/Ru`)** / `+3.87`(`MoO₂(r)/Mo`) eV, `NdTaO₄ (100) // RuO₂ (101)` **`0.28%` (`125 Å²`)**.
3. **이상적 루틸 `MoO₂(r)` (`P4₂/mnm`, 이완 `a=4.762, c=3.234 Å`) 대입**: **`MgTa₂O₆ (001) // MoO₂(r) (001)` = `0.28%`, `22.8 Å²` (`Δθ=0.00°`)** 1:1 정합! (`r-TiO₂ (001) // MoO₂(r) (001)` = `2.41%`, `21.6 Å²`).
4. **이차상 경쟁 (`r-TiO₂` 6원자 `JVASP-5` + `MgTiO₃` `JVASP-9438`)**: `MgO + TiO₂ → MgTiO₃` (`ΔE = -0.224 eV/fu`). `MgTiO₃` 기준 `Mg-NN` 용해 에너지는 `+0.948 eV/V_O` (vs `MgO` `+0.725`)로 상승하나 여전히 **`2Al-NN` (`+1.240 eV/V_O`)보다 유리**. `V_O` 포획(`Mg=+0.058`, `Al=-0.036 eV`) 및 RMSD(`0.097` vs `0.117 Å`) 우위 재현. (`r-TiO₂` `JVASP-5`도 CHGNet `ω_min=-145.4 cm⁻¹` — MPtrj/PBE `A₂u` 소프트모드 과연화 한계).

### (D) Stage 4 최종 v2 Closed-Loop 100점 스코어카드

| 순위 | 추천 스택 | `EOT_eff` (`+0.20 nm`) | 포논 | 최소 `E_f(V_O⁰)` (`RuO₂/Ru`) | 최적 ZSL 정합 | 종합 점수 |
| :---: | --- | :---: | :---: | :---: | :---: | ---: |
| 1 | **`Sr₂HfO₄ / Ru`** | 0.285 nm | `STABLE` (`+30.8`) | +4.40 eV | `Ru` `0.49%` (`106 Å²`) | **90.9** |
| 2 | **`NdTaO₄ / RuO₂`** *(v2 신규)* | 0.410 nm | `STABLE` (`+86.2`) | +4.65 eV | `RuO₂` `0.28%` (`125 Å²`) | **86.3** |
| 3 | **`SrHfO₃(Pnma) / Ru`** *(구제)* | 0.420 nm | `STABLE` (`+65.0`) | +4.92 eV | `Ru` `0.50%` (`143 Å²`) | **81.9** |
| 4 | **`HfTaNO₃ / Ru`** | 0.396 nm | `STABLE` (`+92.0`) | +3.34 eV | `Ru` `0.44%` (`82 Å²`) | **81.6** |
| 5 | **`MgTa₂O₆ / MoO₂(TiN)`** | 0.318 nm | `STABLE` (`+48.9`) | +2.34 eV | `MoO₂(r)` `0.28%` (`23 Å²`) | **81.4** |
| 6 | **`MTO(Mg-TiO₂) / MoO₂`** | 0.370 nm | `SOFT_MODE` (`-145.4`) | +1.41 eV | `TiN` `0.79%` (`98 Å²`) | **60.4** |
