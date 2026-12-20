# 01. 핵심 문헌·연구·수식·GitHub 총정리

본 문서는 **자체 JAX 기반 FEM 대체 프레임워크** 구현에 실제로 필요한 문헌, 수식, 하이퍼파라미터, 오픈소스 URL만 선별하여 정리한 레퍼런스입니다.

---

## 1. HiDeNN (Hierarchical Deep-learning Neural Networks) & HiDeNN-AI

### 핵심 문헌
- **Zhang, L., Cheng, L., Li, H., Gao, J., Yu, C., Domel, R., Yang, Y., Tang, S., & Liu, W. K. (2021).** *Hierarchical deep-learning neural networks: finite elements and beyond.* Computational Mechanics, 67, 207–230.
- **Saha, S., Gan, Z., Cheng, L., Gao, J., Kafka, O. L., Xie, X., Li, H., Tajdari, M., Kim, H. A., & Liu, W. K. (2021).** *Hierarchical deep learning neural network (HiDeNN): An artificial intelligence (AI) framework for computational science and engineering.* Computer Methods in Applied Mechanics and Engineering (CMAME), 373, 113452.
- **HiDeNN-AI (산업/디지털트윈 응용):** HIDENN-AI, LLC (Northwestern Univ. 스핀오프) — 적층제조(AM) 실시간 제어, 복합재 인증, 다중스케일 디지털 트윈 및 Software 2.0/3.0 프레임워크.
- **Ex-HiDeNN (설명가능 확장):** Batley, R. T., Park, C., Liu, W. K., & Saha, S. (2025). *Explainable Hierarchical Deep Learning Neural Networks (Ex-HiDeNN).* Computational Mechanics, arXiv:2507.05498, DOI: `10.1007/s00466-025-02719-w`. (HiDeNN/C-HiDeNN + 변수 분리 검사 + 기호 회귀로 폐형 수식 발견: 피로식, 압입 경도, 항복면 발굴)

### 핵심 수식
1차 Lagrange FEM 형상함수를 부분 연결(partially connected) 2층 MLP로 등가 표현하고, **절점 좌표 $\mathbf{x}^{(j)}$** 를 가중치/편향(학습 가능 파라미터)으로 승격하여 **$r$-adaptivity** 를 달성합니다.

$$u^h(\mathbf{x}; \mathbf{X}, \mathbf{U}) = \sum_{j=1}^{J} N_j(\mathbf{x}; \mathbf{X})\, u_j$$

- 고정된 $\mathbf{X}$에 대해 $\mathbf{U}$를 풀면 표준 FEM과 수학적으로 동일합니다.
- $\mathbf{X}$와 $\mathbf{U}$를 동시에 최적화(손실함수: 에너지 범함수 또는 잔차)하면 자동 메시 재배치($r$-adaptivity)가 수행되어, 적은 절점 수로 응력 집중/구배가 큰 영역을 포착합니다.

### 장점 / 한계
- **장점:** 오프라인 학습 데이터 불필요(Data-Free), Kronecker delta 성질로 Dirichlet 경계조건 정확 부여.
- **한계:** 선형 요소 기반일 때 수렴률이 $O(h)$($H^1$ 노름) 수준으로 제한되며, 고차원 파라메트릭 문제에서 여전히 자유도가 지수적으로 증가.

---

## 2. C-HiDeNN (Convolution Hierarchical Deep-learning Neural Networks)

### 핵심 문헌
- **Lu, Y., Li, H., Zhang, L., Park, C., Mojumder, S., Knapik, S., Sang, Z., Tang, S., Apley, D. W., Wagner, G. J., & Liu, W. K. (2023).** *Convolution hierarchical deep-learning neural networks (C-HiDeNN): finite elements, isogeometric analysis, tensor decomposition, and beyond.* Computational Mechanics, 72(2), 333–362.
- **Park, C., Lu, Y., Saha, S., Xue, T., Guo, J., Mojumder, S., Apley, D. W., Wagner, G. J., & Liu, W. K. (2023).** *Convolution hierarchical deep-learning neural network (C-HiDeNN) with graphics processing unit (GPU) acceleration.* Computational Mechanics, 72(2), 383–409. DOI: `10.1007/s00466-023-02329-4`
- **GitHub:** https://github.com/hachanook/C-HiDeNN_tutorial (GPL-3.0, 가출원 특허 63/407,444)

### 핵심 수식
선형 FEM 형상함수 $N_i(\xi)$ 위에, 인접 절점 패치 $A_s^i$에서 정의된 **컨볼루션 패치 커널 $\mathcal{W}_{s,a,p,j}^i$** 를 합성한 3층 구조입니다. **글로벌 자유도(절점 수)를 늘리지 않고도** 고차 다항식 재현과 높은 연속성($C^k$)을 얻습니다.

$$u^{h,e}(\xi) = \sum_{i \in A^e} N_i(\xi) \sum_{j \in A_s^i} \mathcal{W}_{s,a,p,j}^{i}\!\left(x^{h,e}(\xi)\right)\, \mathbf{u}_j = \sum_{k \in A_s^e} \widetilde{N}_k(\xi)\, \mathbf{u}_k$$

### 핵심 하이퍼파라미터 $(s, a, p)$
- **$s$ (connectivity / patch size):** 컨볼루션에 참여하는 인접 절점 홉(hop) 범위.
- **$a$ (dilation parameter):** 커널 지지 영역(support size) 조절 파라미터.
- **$p$ (polynomial order):** 재현 다항식 차수 (수렴률 및 매끄러움 결정).

### 유지되는 수학적 성질
1. **Kronecker delta:** $\widetilde{N}_k(\mathbf{x}_l) = \delta_{kl}$ → Dirichlet BC 정확 부여.
2. **Partition of Unity (POU):** $\sum_k \widetilde{N}_k(\mathbf{x}) = 1$.
3. **Gauss quadrature 호환:** 부모 좌표 $\xi$ 기반 요소 적분이 그대로 가능하여 기존 FEM 적분 파이프라인 재사용 가능.
4. **무요소(RKPM) 일반화:** Reproducing Kernel Particle Method (RKPM)를 특수 경우로 포함.

---

## 3. HiDeNN-PGD / HiDeNN-TD & C-HiDeNN-TD (Tensor Decomposition)

### 핵심 문헌
- **Zhang, L., Lu, Y., Tang, S., & Liu, W. K. (2022).** *HiDeNN-TD: Reduced-order hierarchical deep learning neural networks.* CMAME, 389, 114414. (arXiv:2105.06363, DOI: `10.1016/j.cma.2021.114414`)
- **Li, H., Knapik, S., Li, Y., Park, C., Guo, J., Mojumder, S., Lu, Y., Chen, W., Apley, D. W., & Liu, W. K. (2023).** *Convolution hierarchical deep-learning neural network tensor decomposition (C-HiDeNN-TD) for high-resolution topology optimization.* Computational Mechanics, 72(2), 363–382.
- **Guo, J., Park, C., Xie, X., Sang, Z., Wagner, G. J., & Liu, W. K. (2024).** *Convolutional Hierarchical Deep Learning Neural Networks-Tensor Decomposition (C-HiDeNN-TD): a scalable surrogate modeling approach for large-scale physical systems.* arXiv:2409.00329.
- **기초 TD 문헌:** Kolda, T. G., & Bader, B. W. (2009). *Tensor decompositions and applications.* SIAM Review, 51(3), 455–500.

### 핵심 수식 (CP / PGD 분해 기반 Space-Time-Parameter)
$I$차원 다변수 함수 $u(p_1, p_2, \dots, p_I)$ 를 **1D C-HiDeNN 기저의 곱의 합(rank-$M$ CP 분해)** 으로 표현합니다.

$$u(\mathbf{p}) \approx \sum_{m=1}^{M} \prod_{i=1}^{I} \left[\widetilde{\mathbf{N}}_{p_i}(p_i)\, \mathbf{u}_{p_i}^{(m)}\right] = \left[\widetilde{\mathbf{N}}_{p_1}(p_1)\mathbf{U}_{p_1}\right] \odot \cdots \odot \left[\widetilde{\mathbf{N}}_{p_I}(p_I)\mathbf{U}_{p_I}\right] \cdot \mathbf{1}_M$$

- **오차 분해 이론 (HiDeNN-PGD):** 총 오차는 $\text{FEM 오차} \oplus \text{모드 축소 오차}$ 의 직합으로 표현되며, 모드 수 $M$ 증가 시 HiDeNN/FEM 해로 수렴.
- **교대 풀이 (A Priori C-HiDeNN-TD, Galerkin):**
  2D Poisson 예제의 경우, 테스트 함수를 각 축에 대해 분리($\delta u_x, \delta u_y$)하면 원래 2D 연립방정식이 두 개의 1D 서브문제의 교대 선형 풀기(ALS 유사)로 분해됩니다.

  $$\mathbf{A}_x \mathbf{U}_x = \mathbf{Q}_x, \qquad \mathbf{A}_y \mathbf{U}_y = \mathbf{Q}_y$$

  여기서 $\mathbf{A}_i \in \mathbb{R}^{M L_i \times M L_i}$, $\mathbf{U}_i \in \mathbb{R}^{M L_i}$.
- **메모리/속도 스케일링 (arXiv:2409.00329 벤치마크):**
  - $51,200^4 = 6.87 \times 10^{18}$ 시공간 격자 해 저장 용량: **단 15.6 MB** (4D 풀 텐서는 저장 불가).
  - 단일 GPU (A6000 48GB)에서 JAX + JIT 기반으로 대규모 과도 확산 해석 수행.

---

## 4. INN (Interpolating Neural Networks) & INN-TD

### 핵심 문헌
- **Park, C., Saha, S., Guo, J., Zhang, H., Xie, X., Bessa, M. A., Qian, D., Chen, W., Wagner, G. J., Cao, J., & Liu, W. K. (2025).** *Unifying machine learning and interpolation theory via interpolating neural networks.* Nature Communications, 16(1). (arXiv:2404.10296)
- **Guo, J., et al. (2025).** *Interpolating Neural Network-Tensor Decomposition (INN-TD).* ICML / PMLR v267.
- **GitHub:** https://github.com/hachanook/pyinn (JAX 기반, CC BY-NC 4.0)

### 핵심 수식 (그래프 기반 통합 표현)
도메인을 노드 $J$개, 엣지 $E$개의 그래프(비정형/정형 메시 모두 가능)로 변환하고, 각 노드는 좌표 $\mathbf{x}^{(j)} \in \mathbb{R}^I$ 와 값 $\mathbf{u}^{(j)} \in \mathbb{R}^L$ 을 가집니다.

1. **$Q$-스텝 메시지 패싱 (함수 반환):**
   $$N^{[q](j)}(\mathbf{x}) = \mathcal{M}^{[q]}\!\left(\mathbf{x}^{(j)},\, \{\mathbf{x}^{(k)}, \mathbf{e}^{(j,k)} \mid k \in \mathcal{N}^s(j)\},\, N^{[q-1](j)}(\mathbf{x})\right), \quad q = 1, \dots, Q$$
   - $Q=1, s=1$: 선형 FEM
   - $Q=2, s \ge 2$: C-HiDeNN / GFEM
   - $Q \ge 2, s = \text{max}$: 비국소 무요소(Meshfree) 근사

2. **Readout 연산 (보간 연산자 $\mathcal{J}$):**
   $$\mathcal{J}\mathbf{u}(\mathbf{x}) = \sum_{j=1}^{J} N^{(j)}(\mathbf{x})\,\mathbf{u}^{(j)} = \mathbf{U}\,\boldsymbol{\mathcal{X}}(\mathbf{x})$$

3. **정규 격자 텐서 분해 파라미터 수 비교 ($I$입력, 1출력, 축당 $J_i$절점, 모드 $M_i$):**

   | 방식 | 식 | 파라미터 수 (고정 $\mathbf{X}$) | 스케일링 |
   |---|---|---|---|
   | Full Interpolation | $\mathbf{U}\boldsymbol{\mathcal{X}}(\mathbf{x})$ | $\prod_{i=1}^{I} J_i$ | 지수 $O(J^I)$ |
   | **Tucker TD** | $\boldsymbol{\mathcal{G}} \times_1^2 (\mathcal{J}_1\mathbf{u})^T \cdots \times_I^2 (\mathcal{J}_I\mathbf{u})^T$ | $\prod_{i=1}^{I} M_i + \sum_{i=1}^{I} M_i J_i$ | 선형 $O(I M J)$ + 코어 |
   | **CP TD** | $\sum_{m=1}^{M} [\mathcal{J}_1^m\mathbf{u}(x_1) \odot \cdots \odot \mathcal{J}_I^m\mathbf{u}(x_I)]$ | $M \sum_{i=1}^{I} J_i$ | 선형 $O(I M J)$ |

4. **단일 아키텍처 3대 태스크 손실함수:**
   - **Trainer (데이터 학습):** $\min_{\mathbf{U}, \mathbf{X}} \frac{1}{K} \sum_k (\mathcal{J}\mathbf{u}(\mathbf{x}_k^*) - \mathbf{u}_k^*)^2$
   - **Solver (Data-Free PDE 해석):** $\min_{\mathbf{U}, \mathbf{X}} \int \delta\mathbf{u} \cdot \mathcal{L}[\mathcal{J}\mathbf{u}(\mathbf{x}, t, \boldsymbol{\theta}; \mathbf{U}, \mathbf{X})]\, d\mathbf{x}\,dt\,d\boldsymbol{\theta}$ (강한 Dirichlet/초기조건 부여 가능)
   - **Calibrator (역해석/파라미터 보정):** $\mathbf{x}^* = \arg\min_{\mathbf{x}} \frac{1}{K} \sum_k (\mathcal{J}\mathbf{u}(\mathbf{x}) - \mathbf{u}_k^*)^2$

### S-T-P 벤치마크 (L-PBF 금속 적층제조 열전달, arXiv:2404.10296 Table 1)
- 입력 8차원(3D 공간 + 시간 + 4D 공정 파라미터), 해상도 **8 μm**, 오프라인 시뮬레이션 **1회**, 시간 **15분**, 저장용량 **0.0737 GB** ($R^2 = 0.9969$).
- 비교: 데이터 기반 FDM (2,600년, $7.82 \times 10^8$ GB), VMS FEM (9년, $8.79 \times 10^6$ GB).

---

## 5. JAX-FEM (미분가능 FEM 레퍼런스)

### 핵심 문헌 & GitHub
- **Xue, T., Liao, S., Gan, Z., Park, C., Xie, X., Liu, W. K., & Cao, J. (2023).** *JAX-FEM: A differentiable GPU-accelerated 3D finite element solver for automatic inverse design and mechanistic data science.* Computer Physics Communications, 291, 108802.
- **GitHub:** https://github.com/deepmodeling/jax-fem (GPL-3.0)

### 재사용 가능한 핵심 설계 패턴
- 2D(tri/quad), 3D(tet/hex) 1차·2차 요소, Gauss 적분 테이블 생성.
- 재료 구성방정식(열전달, 선형탄성, 초탄성, 거시/결정소성)을 순수 JAX 함수로 작성 → `jax.jacfwd`/`jax.jacrev`/`jax.grad`로 접선강성행렬(consistent tangent) 자동 유도.
- `jax.experimental.sparse` / PETSc / Krylov(CG, GMRES) / Newton-Raphson 솔버 인터페이스.
- Implicit differentiation (음함수 정리) 기반 역해석/위상최적화 민감도 자동 계산.

---

## 6. 무요소법(Meshfree) 진화 & Data-Free 학습 레퍼런스

### 핵심 문헌 & GitHub
- **Du, H., & He, Q. (2024).** *Neural-integrated meshfree (NIM) method: A differentiable programming-based hybrid solver for computational mechanics.* CMAME, 427, 117024.
- **Du, H., Guo, B., & He, Q. (2024).** *Differentiable Neural-Integrated Meshfree Method for Forward and Inverse Modeling of Finite Strain Hyperelasticity.* arXiv:2407.11183.
- **GitHub:** https://github.com/IntelligentMechanicsLab/NIM-Tutorial (JAX 구현)

### 핵심 수식
1. **Reproducing Kernel (RK) 형상함수:**
   $$\Psi_I(\mathbf{x}) = \mathbf{p}^{[p]T}(\mathbf{0})\, \mathbf{A}^{-1}(\mathbf{x})\, \mathbf{p}^{[p]}(\mathbf{x}_I - \mathbf{x})\, \phi_a(\mathbf{x}_I - \mathbf{x})$$
   $$\mathbf{A}(\mathbf{x}) = \sum_{I \in \mathcal{S}_x} \mathbf{p}^{[p]}(\mathbf{x}_I - \mathbf{x})\, \mathbf{p}^{[p]T}(\mathbf{x}_I - \mathbf{x})\, \phi_a(\mathbf{x}_I - \mathbf{x})$$
   Cubic B-spline 커널 ($C^2$ 연속, $z = \|\mathbf{x}_I - \mathbf{x}\|/a$):
   $$\phi_a(z) = \begin{cases} \frac{2}{3} - 4z^2 + 4z^3, & 0 \le z \le \frac{1}{2} \\ \frac{4}{3} - 4z + 4z^2 - \frac{4}{3}z^3, & \frac{1}{2} < z \le 1 \\ 0, & z > 1 \end{cases}$$

2. **접선강성행렬 없는(Tangent-Free) 대변형 초탄성 AD:**
   - 변형률 에너지 밀도 $W(\mathbf{F})$ 만 정의하면 1st Piola-Kirchhoff 응력을 `jax.vmap(jax.grad(W))` 로 직접 획득:
     $$\mathbf{P} = \frac{\partial W}{\partial \mathbf{F}}$$
   - 국소 Petrov-Galerkin 약형 잔차(NIM/h: Heaviside, NIM/c: cubic B-spline 테스트 함수)의 제곱합을 L-BFGS-B(`jaxopt.ScipyMinimize`)로 최소화 → **레이블 데이터 전혀 없이(Data-Free)**, **뉴턴 접선강성 유도 없이** 대변형 해 도출.

3. **필수 경계조건(EBC) 처리:**
   - C-HiDeNN/FEM 기반: Kronecker delta 성질로 **강한(Exact) 부여**.
   - 순수 무요소(RK) 기반: **Boundary Singular Kernel Method** 로 $\tilde{\Psi}_I(\mathbf{x} \to \mathbf{x}_I) = 1$, $\Psi_J(\mathbf{x} \to \mathbf{x}_I) = 0$ 만족시켜 페널티 없이 부여.
