# WHT-HTO 전 저장소 코드 리뷰 보고서 (`2026-12-26`, `v3.18.0`)

> **검토 범위**: `src/wht_hto/` 전 70개 파일(실 소스 53 `.py`), `app/` (`server.py` + `static/` 6종), `examples/stage1_static/S10~S15`·`common_to_highres.py`·`benchmark_guides.py`, 수정 테스트 5종
> **검토 방식**: 4개 독립 읽기 전용 서브에이전트 병렬 전수 검토 + 메인 에이전트 핵심 P0 라인 교차 검증
> **집계**: **P0 = 11건**, **P1 = 37건**, **P2 = 28건**, **P3 = 18건** (총 94건)

| 영역 | P0 | P1 | P2 | P3 | 리뷰어 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Core API · Optimization · Backends · MBD | 3 | 10 | 6 | 5 | `Core API & Optimization Reviewer` |
| Solvers · Dynamics · Geometry | 2 | 10 | 9 | 4 | `Solvers & Dynamics Reviewer` |
| Kratos Adapter · Verification · Visualization | 4 | 9 | 6 | 5 | `Kratos Verification & Viz Reviewer` |
| Studio App · Catalog · S10~S15 · Tests | 2 | 8 | 7 | 4 | `Studio App & S10-S15 Reviewer` |
| **합계** | **11** | **37** | **28** | **18** | — |

---

## 1. Core API · Optimization · Backends · MBD

### P0 (전수 수정 대상)
- **[Core P0-1]** `[Fixed in v3.18.0]` `src/wht_hto/api.py:1211,1558,1670,2922` — `include_inertia=False` 동적 ESL 케이스가 `"kind": "force"` 및 `inertia_kinematics=None`으로 저장되어 Beyond-ESL(`modal_adjoint`/`direct_adjoint`) 및 `check_gradients`에서 정적 하중으로 오분류·이중 합산됨. → ESL 항목에 `"is_esl": True` 명시 및 `not c.get("is_esl", False)` 필터링.
- **[Core P0-2]** `[Fixed in v3.18.0]` `src/wht_hto/api.py:2296-2311,2356-2362`, `src/wht_hto/optimization/responses.py:291` — `evaluate_pnorm_stress_constraint`에 `K_full`/`spcd_dofs_list` 미전달 및 `free_k.size == 0` 미방어. → 상태 dict에 `K_full`/`spcd_dofs_list` 포함 전달 + `if free_k.size > 0:` 가드.
- **[Core P0-3]** `[Fixed in v3.18.0]` `src/wht_hto/api.py:1718-1720,1903-1910` — `use_itd_bc=True` + `elem_vol_frac` 서브-셀 모드에서 `c_val`/`dc_case`/`e_l` 계산에 `elem_vol_frac` 누락. → `E_el_eff = E_el * vf_sub`, `dE_dr_eff = dE_dr * vf_sub` 적용.

### P1
- **[Core P1-1]** `[Fixed in v3.18.0]` `src/wht_hto/api.py:556,1579,1593,1621,1635,2934,2946,3025-3030` — `axis_scales` 미적용(`lc.timeseries` 직사용) → `axis_scaled_timeseries()` 통일.
- **[Core P1-2]** `[Fixed in v3.18.0]` `src/wht_hto/api.py:2219,2448,2495` — `volume_preserving_eta` 음함수 보정항 `(1.0 - rho_min)` 누락, OC 경로 보정 생략, `enable_robust_projection` + `enable_volume_preserving_eta` 동시 분기 오류.
- **[Core P1-3]** `[Fixed in v3.18.0]` `src/wht_hto/api.py:1405` (연관 `config.py:36`, `responses.py:176`) — `min_freq_hz=0.0` 허용 후 `responses.py`에서 `ValueError` 크래시 → `0.0`을 `None`으로 정규화.
- **[Core P1-4]** `[Fixed in v3.18.0]` `src/wht_hto/api.py:1416-1424` — `optimizer` 미검증으로 오타/비지원 값 시 제약·Beyond-ESL 조용히 무시 → `"native_oc" -> "oc"` 별칭 + 화이트리스트 검증.
- **[Core P1-5]** `[Fixed in v3.18.0]` `src/wht_hto/api.py:1436-1474` — `two_stage_esl_warmstart` Stage 1 재귀 호출에서 13개 인자 누락 → 전수 포워딩.
- **[Core P1-6]** `[Fixed in v3.18.0]` `src/wht_hto/api.py:2731,3085-3086` — `polish_with_kratos()`가 `meta.get("vol_frac")`/`meta.get("penal")` 잘못된 키 조회 → `metadata["constraints"]`에 `"penal"` 저장 및 정확 조회.
- **[Core P1-7]** `[Fixed in v3.18.0]` `src/wht_hto/mbd/signal_conditioning.py:18` — `filtfilt` 경계 길이 `<` 오류(`<=`여야 함) 및 `dt <= 0`/`cutoff_hz <= 0` 미검증.
- **[Core P1-8]** `[Fixed in v3.18.0]` `src/wht_hto/optimization/nlopt_optimizer.py:185-189` — `ForcedStop` 분리 및 범용 `RuntimeError` 삼킴 제거.
- **[Core P1-9]** `[Fixed in v3.18.0]` `src/wht_hto/mbd/csv_mujoco_adapter.py:61`, `src/wht_hto/mbd/locomotion_profiles.py:239` — `encoding="utf-8"` 누락.
- **[Core P1-10]** `[Fixed in v3.18.0]` `src/wht_hto/api.py:454,1971-1973,2335,3051,3088` — 루프 진입 전 취소 시 빈 `compliance_history` `IndexError` 및 NLopt 취소 후 불필요 재평가.

### P2 / P3 (백로그 — `cli.py:24` 포함)
- **[Core P2-1]** `[Backlog]` `eslm_outer_loop.py` SI 단위 불일치 / `python_module` 경로 / Kratos 10.4.4 OptApp 스키마 미호환 / 미사용 `PipelineResult`.
- **[Core P2-2]** `[Backlog]` `manufacturing_filters.py` `apply_am_overhang_filter_3d`(비보정 `p=20`) vs `am_overhang_forward_and_vjp`(Langelaar `p=40`) 및 중복 `heaviside_projection`.
- **[Core P2-3]** `[Backlog]` `native_oc_mma.py` 순수 SPCD 클램핑 / `sqrt(lo*hi)` 극단 스케일 / 전량 void `NaN` / `robust_projection` 최종 OC 이력.
- **[Core P2-4]** `[Backlog]` `ipopt_optimizer.py` 1-entry 캐시 부재 및 무제한 `dict` 캐시.
- **[Core P2-5]** `[Backlog]` `regularization.py` `HelmholtzFilter3D._spectral_denom()` 매 호출 재계산.
- **[Core P2-6]** `[Backlog]` `api.py:867-875` `from_config` 일부 제조 제약 미전달 / `_eval_beyond_esl` SPCD 혼합 스킵 / `check_gradients` `robust_projection` 미반영.
- **[Core P3-1]** `[Fixed in v3.18.0]` `src/wht_hto/cli.py:24` — `M01..M08` 하드코딩 → `list_models()` 동적 범위.
- **[Core P3-2~5]** `[Backlog]` `csv_mujoco_adapter.py` `det(R)>0`/비단조 검증, `nlopt_optimizer.py` `_inner_maxeval_applied` 초기화, `locomotion_profiles.py` 독스트링 오기, `eslm_outer_loop.py` 빈 `omegas` 가드.

---

## 2. Solvers · Dynamics · Geometry

### P0 (전수 수정 대상)
- **[Solvers P0-1]** `[Fixed in v3.18.0]` `src/wht_hto/solvers/parametric_chidenn_td.py:1175,1235` — `solve_parametric_chidenn_td_5d` 기본 `fixed_x_nodes=None`이 `solve_pure_pgd_als`에 그대로 전달되어 `TypeError` 크래시. → 기본값 `(0,)` 및 fallback 보정.
- **[Solvers P0-2]** `[Fixed in v3.18.0]` `src/wht_hto/solvers/parametric_chidenn_td.py:1278-1291,1105-1108,1315-1317` — 비평면 `fixed_dofs` 페널티 행렬이 `k_red_terms[0]`에 합산되어 `coeff_fns[0]`이 페널티에도 곱해짐(`0`이면 BC 소실, 음수면 SPD 붕괴). → `ParametricSolution5D.K_red_pen` 분리 보관 및 조립.

### P1
- **[Solvers P1-1]** `[Fixed in v3.18.0]` `src/wht_hto/solvers/parametric_chidenn_td.py:424-426,506-508` — 4D `max_scale` 산정에 `op`의 1D 강성 대각 크기(`E0*h`) 누락.
- **[Solvers P1-2]** `[Backlog]` `src/wht_hto/solvers/itd_sdf_blending.py:373-416` — `solve_parametric_itd_4d`가 `tanh`/`linear` 경계층 및 비영 SPCD에 사후 투영만 적용(`exact_mask`·동차 BC 권장, 보정은 Track D 연계).
- **[Solvers P1-3]** `[Fixed in v3.18.0]` `src/wht_hto/solvers/chidenn_td_solver.py:1792,1815-1817`, `src/wht_hto/solvers/itd_sdf_blending.py:244,257-259` — PCG breakdown 절대 기준 `pAp <= 1e-30` 및 `rz_new <= 0`/`NaN/Inf` 가드 부재.
- **[Solvers P1-4]** `[Fixed in v3.18.0]` `src/wht_hto/solvers/chidenn_td_solver.py:1703-1713` — Deflated PCG `np.linalg.inv(a_defl)` 랭크 결손 미방어 → `eigh` 필터링 의사역행렬 적용.
- **[Solvers P1-5]** `[Fixed in v3.18.0]` `src/wht_hto/solvers/greedy_rb_surrogate.py:198` — `fit_greedy_rb` MGS 절대 기준 `1e-12` → `u_norm` 대비 상대 기준.
- **[Solvers P1-6]** `[Fixed in v3.18.0]` `src/wht_hto/solvers/parametric_chidenn_td.py:1221-1241,1106-1112,1315-1321` — 5D `solve_reduced_galerkin`/`theta_grid` 대각 정규화 + `lstsq` 폴백 적용 (fallback `affine_terms` 가중합 개선은 Backlog).
- **[Solvers P1-7]** `[Backlog]` `src/wht_hto/solvers/hidenn_fem_solver.py:36-38,76-89,285-315,403-436` — 좌수계 `tet4` / 뒤틀린 `hex8` 생성 시 방향 정규화 및 `det(J)>0` 검증.
- **[Solvers P1-8]** `[Fixed in v3.18.0]` `src/wht_hto/geometry/unstructured_mesh.py:449-466` — `_parse_gmsh_msh` 바이너리 `.msh` UTF-8 선디코딩 `UnicodeDecodeError` 크래시 → 헤더만 바이너리 읽기.
- **[Solvers P1-9]** `[Fixed in v3.18.0]` `src/wht_hto/dynamics/spacetime_pgd_solver.py:91-92,796-845` — Newmark 무조건 안정성 조건(`beta >= 0.25*(gamma+0.5)^2`) 및 `max_carry_modes==0` 경계 점프 오보고 수정.
- **[Solvers P1-10]** `[Fixed in v3.18.0]` `src/wht_hto/solvers/itd_sdf_blending.py:194-202` — `3×3` 블록 역행렬 상대 임계값 + 특이 블록 대각 역수 폴백.

### P2 / P3
- **[Solvers P2-2]** `[Fixed in v3.18.0]` `src/wht_hto/solvers/greedy_rb_surrogate.py:233-249` — 이미 선택된 후보 `if i in selected_set: continue` 스킵.
- **[Solvers P2-1, P2-3~9, P3-1~4]** `[Backlog]` `modal_transient_adjoint.py` `f_full_t` 비구체화 최적화, `modal_cms.py` `lu_ii` `OPinv` 재사용, `parametric_chidenn_td.py` `solve_parametric_frf_4d` CP 재사용, `nonneg_cp_hals.py` 상대 `norm_Y` 기준, `spacetime_pgd_solver.py` 공유 경계 스텝 귀속 통일, `transient_newmark.py` 비감쇠 공진 가드, `predict_and_correct.py` 비가중 잔차 병행, `surface_mesh_io.py` `bbox` 일치 검증, `node_morphing_td.py` 좌표 중심 규약, `esl_extractor.py` `t_arr` 검증, `rom_inn_surrogate.py` 상대 `eps`, `modal_1d_td.py` `keep` 공집합 가드.

---

## 3. Kratos Adapter · Verification · Visualization

### P0 (전수 수정 대상)
- **[Kratos P0-1]** `[Fixed in v3.18.0]` `src/wht_hto/verification/surrogate_gap_check.py:20-26` — `NaN` 입력 시 `requires_kratos_polish=False` 오판 → `not (isfinite(u_gap) and isfinite(f_gap))` 시 `True` 강제.
- **[Kratos P0-2]** `[Fixed in v3.18.0]` `src/wht_hto/verification/static_vs_dynamic.py:107,117,141,155`, `modal_dynamic.py:143`, `implicit_dynamic.py:290` — `fixed_dofs` 미전달로 롤러/대칭 BC를 XYZ 완전고정으로 오검증 → 두 Kratos 러너에 `fixed_dofs` 인자 추가 및 전달.
- **[Kratos P0-3]** `[Fixed in v3.18.0]` `src/wht_hto/verification/static_vs_dynamic.py:85-92,130,145` — `penal` 및 `axis_scaled_timeseries()` 미전달 → 일관 전달.
- **[Kratos P0-4]** `[Fixed in v3.18.0]` `src/wht_hto/kratos_adapter/kratos_opt_runner.py:456-490` — NLopt 모드 `volume_preserving_eta` rank-1 음함수 미분 보정 누락 → `drp_deta_raw` 캐시 및 pullback 보정 반영.

### P1
- **[Kratos P1-1]** `[Fixed in v3.18.0]` `src/wht_hto/kratos_adapter/kratos_opt_runner.py:556-558` — 다중 하중케이스 최종 von Mises 응력 마지막 케이스만 반영 → 전 케이스 `np.maximum` 포락선 집계.
- **[Kratos P1-2]** `[Fixed in v3.18.0]` `src/wht_hto/kratos_adapter/apply_esl_nodal_load_process.py:7-10` — docstring `"kratos_module": ""` 설정 크래시 → 키 제거 및 정확한 패키지 경로 기재.
- **[Kratos P1-3]** `[Backlog]` `src/wht_hto/kratos_adapter/apply_esl_nodal_load_process.py:113-116,161` — 조건 타입명 기준 중복 체크 및 `ExecuteInitialize()` 이동.
- **[Kratos P1-4]** `[Fixed in v3.18.0]` `src/wht_hto/kratos_adapter/implicit_dynamic.py:345-351,456` — `dt_s <= 0` 미검증 및 `end_time` IEEE-754 누적 오차 → `dt_s > 0` 검증 및 `(n_steps + 0.5) * dt_s`.
- **[Kratos P1-5]** `[Backlog]` `src/wht_hto/verification/full_transient_audit.py:88-109,166-190` — 단일 모드 변위 피크 선정(다중 후보 정적 보정 포락선 권장) 및 빈/비양수 입력 검증.
- **[Kratos P1-6]** `[Fixed in v3.18.0]` `src/wht_hto/verification/connectivity_gate.py:30-31,38,49-56` — `NaN` 잔존, 비-bool `hub_*_mask` 정수 인덱싱 오동작, 단일 허브 void False Positive 수정.
- **[Kratos P1-7]** `[Fixed in v3.18.0]` `src/wht_hto/visualization/benchmark_report_html.py:390,405,408-409,549-550,557-558` — `href`/`src` 스킴 미검증 XSS 위험 → `_safe_url()` 추가.
- **[Kratos P1-8]** `[Fixed in v3.18.0]` `src/wht_hto/visualization/benchmark_dashboard.py`, `motion_esl_dashboard.py` — 예외 시 Matplotlib `Figure` 누수 → `try ... finally: plt.close(fig)`.
- **[Kratos P1-9]** `[Fixed in v3.18.0]` `src/wht_hto/visualization/benchmark_dashboard.py:121-129`, `solid_voxel_plot.py:51,66,86` — `NaN`/`Inf` 컬러 스케일 붕괴 및 비-bool `solid` 크래시 수정.

### P2 / P3
- **[Kratos P2-1]** `[Fixed in v3.18.0]` `mdpa_bridge.py:53,61,67`, `implicit_dynamic.py:604,611,617` — Kratos `Properties ID: 1` 덮어쓰기 경고 → 초기 `Properties 0` 변경.
- **[Kratos P2-2]** `[Fixed in v3.18.0]` `modal_dynamic.py`, `implicit_dynamic.py`, `kratos_opt_runner.py` — `ModifyAfterSolverInitialize` Deprecation 경고 → 오버라이드 공용화.
- **[Kratos P2-3~6, P3-1~5]** `[Backlog]` `kratos_opt_runner.py` `n_iter<=0`/`_des_count==0`/polish 인자 포워딩, `motion_esl_dashboard.py` 한글 폰트/`tight_layout`, `static_vs_dynamic.py` Kratos 비활성 폴백 주의 표기, `vtk_stl_exporter.py` 필드명 공백 정제, `mdpa_bridge.py` `:.16e` 정밀도, `full_transient_audit.py` 중복 함수, `implicit_dynamic.py` 요소 타입 화이트리스트, `visualization/__init__.py` export, `benchmark_report_html.py` index 배지 파라미터화.

---

## 4. Studio App · Catalog · S10~S15 · Tests

### P0 (전수 수정 대상)
- **[Studio P0-1]** `[Fixed in v3.18.0]` `examples/stage1_static/common_to_highres.py:106-113`, `src/wht_hto/examples_catalog.py:383,405` — 검증 시 `ref_point=arrow_origin`이 `DesignProblem.solve()` 도심 기준(`ref_point=None`)과 불일치(`M10` +5mm/+6,000 N·mm, `M12` -9mm/-10,800 N·mm 편심 모멘트 혼입). → `ref_point=None` 및 `arrow_origin` 도심 정렬 후 `S11/S13` 재실행.
- **[Studio P0-2]** `[Fixed in v3.18.0]` `app/server.py:580-606`, `examples_catalog.py:600` — `mujoco_si` CSV 업로드 시 미변환 저장으로 최적화에서 모멘트/가속도 1,000× 과소 적용. → 저장 전 `mm_N_s` 정규화(×1000, `gz=-9810.0`).

### P1
- **[Studio P1-1]** `[Fixed in v3.18.0]` `app/static/js/main.js`, `app/server.py:514` — CAD 파일명/로드케이스명 `innerHTML` 비이스케이프 DOM XSS → `escapeHtml()` 헬퍼 + 표시 이름 정제.
- **[Studio P1-2]** `[Fixed in v3.18.0]` `app/server.py:953-963` 등 — `POST /api/run` 동시 실행 가드 누락 및 `_JOBS`/`JobState` lock 미보호 → 센티넬 등록 및 `_JOBS_LOCK`/`js.lock` 보호.
- **[Studio P1-3]** `[Fixed in v3.18.0]` `app/static/js/viewer3d.js:582,600-608` — Three.js 임시 `BoxGeometry`, `renderSpcCones` 원본 `mat`, `InstancedMesh` GPU 메모리 누수 → `.dispose()` 적용.
- **[Studio P1-4]** `[Fixed in v3.18.0]` `app/server.py:530-542` — CAD 업로드 직후 `cad_meta`에 `Lx/Ly/Lz` 누락으로 `#meshInfo` `NaN` 표시 → `Lx/Ly/Lz` 키 추가.
- **[Studio P1-5]** `[Fixed in v3.18.0]` `app/server.py:491-495,580-606`, `src/wht_hto/examples_catalog.py:214-216` — `b64decode` 선할당 DoS 및 퇴출 CAD/CSV 디스크 누수 → 사전 길이 차단 + `unlink` 정리(CSV 16개 상한).
- **[Studio P1-6]** `[Backlog]` `app/static/js/main.js:425-483` — 클라이언트 폴백 프리뷰(`buildClientFallbackPreview`)의 `M09~M14` `geometry_kind` 미지원.
- **[Studio P1-7]** `[Fixed in v3.18.0]` `src/wht_hto/examples_catalog.py:387-390,397-405` — `nz=2`에서 `c_frame`/`void_torsion` 공극-비설계 충돌 방지(`open_z0 < open_z1`).
- **[Studio P1-8]** `[Fixed in v3.18.0]` `app/static/js/main.js:1220-1244` — 후속 작업 실패 시 `state.currentJobId` 오염 → `activeJobId` / `completedJobId` 분리.

### P2 / P3
- **[Studio P2-2]** `[Fixed in v3.18.0]` `app/server.py:642-648` — SSE `json.dumps` `NaN`/`Infinity` 정제.
- **[Studio P2-3]** `[Fixed in v3.18.0]` `app/static/index.html:47,426`, `main.js:244,1322-1324` — `14종` 표기, 하중면 일반화, `MOUSE_HINTS` 복원.
- **[Studio P2-4]** `[Fixed in v3.18.0]` `app/static/js/main.js:1026-1048` — `selectFrame` 비동기 역전 레이스 가드.
- **[Studio P2-5]** `[Fixed in v3.18.0]` `common_to_highres.py`, `run_s10_s15_highres_suite.py`, `benchmark_guides.py` — `--no-kratos` 시 `"Python 3D FEM 자체 검증"` 조건부 표기.
- **[Studio P2-6]** `[Fixed in v3.18.0]` `examples/benchmark_guides.py:51-57,73-87` — `_nav_for` 존재 페이지 기반 인접 링크 생성.
- **[Studio P3-2]** `[Fixed in v3.18.0]` `common_to_highres.py:299` — `f"CPU {n_iter}회 순차 실행"` 동적화.
- **[Studio P2-1, P2-7, P3-1, P3-3, P3-4]** `[Backlog]` `RunJobRequest` 벡터 길이/크기 사전 검증, 추가 계약 테스트, 구 주석/테스트명 정리, `s10~s15` 패키지 경로 임포트.

---

## 5. 이상 없음 확인 파일 (Verified Clean)
- Core/MBD/Backends: `inertia_loads.py`, `enforced_motion.py`, `warm_start_bank.py`, `loadcases.py`, `backends/{device_manager,warp_backend,jax_backend}.py`, `__init__.py` (POSIX 전용 코드 0건).
- Solvers/Dynamics/Geometry: `solvers/{__init__,base_solver,chidenn_1d_basis}.py`, `dynamics/{__init__,direct_transient_adjoint}.py`, `geometry/{__init__,mesh_model,mpc_coupling,voxel_sdf}.py`.
- Kratos/Verification/Viz: 전 17개 파일 UTF-8·Windows 경로·Zero-Mocking 준수, `vtk_stl_exporter.py` IEEE Binary STL 규격/와인딩/공메시 정상, `kratos_adapter/__init__.py`, `verification/__init__.py`.
- Studio/Tests: `app/static/style.css`, `app/static/js/charts.js`, `index.html↔main.js` DOM ID 전원 일치, `tests/test_studio_all_in_one.py`.
