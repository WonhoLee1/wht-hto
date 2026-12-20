# 70 kgf Humanoid Lower-Limb MBD Profiles (`mm-N-s`)

생체역학 및 휴머노이드 보행·주행 문헌(Hamner & Delp 2013, Stergiou et al., Cereatti et al. 2024, Winter 보행 기준)을 토대로 **체중 70 kgf ($1\,\text{BW} = 686.7\,\text{N}$)** 기준 하체 링크(종아리·허벅지·발목·다리)의 6-DoF 하중 및 강체 가속도 시계열을 `1000 Hz` (`dt=0.001 s`), 내부 표준 단위계(`mm-N-s-MPa-tonne`)로 생성한 기본 프로파일입니다.

| 파일명 | 스텝 수 (길이) | 최대 축력 $|F_x|$ | 최대 피치 모멘트 $|M_y|$ | 최대 축가속도 $|a_x|$ | 최대 각속도 $|\omega_y|$ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `shank_walking_70kg.csv` | 1051 (1.05 s) | 881 N | 105.0 N·m | 3.0 g | 4.1 rad/s |
| `shank_running_70kg.csv` | 721 (0.72 s) | 1682 N | 191.8 N·m | 8.5 g | 10.8 rad/s |
| `thigh_running_70kg.csv` | 721 (0.72 s) | 1614 N | 176.4 N·m | 4.5 g | 7.4 rad/s |
| `ankle_multigait_70kg.csv` | 1001 (1.00 s) | 1717 N | 191.8 N·m | 9.5 g | 5.3 rad/s |
| `leg_jump_landing_70kg.csv` | 401 (0.40 s) | 2294 N | 223.7 N·m | 11.0 g | 5.9 rad/s |

## 재생성 / 체중 변경
```powershell
uv run python -m wht_hto.mbd.locomotion_profiles
```
또는 `wht_hto.mbd.locomotion_profiles.generate_default_70kg_profiles('data/profiles', body_mass_kg=75.0)`로 원하는 체중에 맞춰 즉시 재생성할 수 있습니다.
