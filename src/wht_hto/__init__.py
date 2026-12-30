"""WHT-HTO: High-Level Python Library for 3D Static & Dynamic Topology Optimization.

Unified FP64 framework combining Matrix-Free C-HiDeNN-TD / PCG / 3D GMG,
``+PC+RB`` Deflated/Recycled PCG, ``+ITD`` SDF blending (0.0 BC leakage),
Intel MKL ``PyPARDISO (mtype=2/-2/11)`` with SciPy ``splu`` fallback,
the Smart Auto-Router (``solver_mode="auto"``), NLopt/IPOPT/OC optimizers,
OptiStruct-grade manufacturing constraints, and Kratos Multiphysics ``10.4.4``
independent verification.

Internal units are strictly ``mm - N - s - MPa - tonne``. Densities passed via
``density_kg_m3`` are converted automatically (``x1e-12``), and MuJoCo SI CSVs
are converted at the boundary via ``input_units="mujoco_si"``.

Quickstart Cheat-Sheet:
    1. **Zero-Config Smart Auto-Router** (recommended default):

       >>> from wht_hto import DesignProblem, ForceLoadCase
       >>> prob = DesignProblem.from_box(nx=24, ny=8, nz=10, Lx=240, Ly=80, Lz=100)
       >>> prob.add_loadcase(ForceLoadCase(name="Tip", force_N=(0.0, 0.0, -1000.0)))
       >>> res = prob.solve(vol_frac=0.35, n_iter=20)  # solver_mode="auto", preconditioner="auto"
       >>> print(res.metadata["router_decision"]["reason"])

    2. **External CAD / STL / OBJ with automatic ``+ITD`` sub-cell voxelization**:

       >>> prob = DesignProblem.from_surface_mesh("part.stl", nx=24, ny=8, nz=10)
       >>> res = prob.solve(vol_frac=0.40, n_iter=20)  # auto-enables +ITD (0.0 leakage)

    3. **Dynamic MBD / Outer ESL (or Beyond-ESL ``modal_adjoint`` / ``direct_adjoint``)**:

       >>> from wht_hto import DynamicMBDLoadCase
       >>> dyn = DynamicMBDLoadCase.from_csv("data/profiles/shank_running_70kg.csv")
       >>> res = DesignProblem.from_preset("M05").add_loadcase(dyn).solve(vol_frac=0.35, n_iter=16)

    4. **Direct Sparse Solver (``PyPARDISO mtype=2/-2/11`` → ``SciPy splu`` fallback)**:

       >>> from wht_hto import factorize_sparse
       >>> with factorize_sparse(K_ff, matrix_type="spd") as fac:
       ...     u = fac.solve(f_ff)

    5. **Explicit GMG / Smart Router Inspection**:

       >>> from wht_hto import GMGConfig, resolve_smart_solver_plan
       >>> plan = resolve_smart_solver_plan(n_dof=18_000, nx=32, ny=12, nz=12, pardiso_available=True)
       >>> cfg = GMGConfig(device="auto", n_pre_smooth=2, n_post_smooth=2)
"""
from wht_hto.api import DesignProblem, KratosVerificationReport, OptimizationResult
from wht_hto.config import (
    ComputeConfig,
    FrameworkConfig,
    ManufacturingConfig,
    MaterialConfig,
    OptimizationConfig,
    SolverConfig,
    VerificationConfig,
    load_config,
)
from wht_hto.dynamics.direct_transient_adjoint import (
    DirectTransientAdjointConfig,
    DirectTransientAdjointResult,
    evaluate_direct_transient_objective_and_grad,
    revolve_schedule,
)
from wht_hto.dynamics.esl_extractor import ModalESLExtraction
from wht_hto.dynamics.modal_1d_td import (
    SeparatedModalResult,
    solve_1d_beam_modal_upper_bound,
    solve_3d_separated_td_eigenmodes,
)
from wht_hto.dynamics.modal_cms import (
    CraigBamptonReductionResult,
    build_craig_bampton_cms,
    solve_full_fem_eigenmodes,
)
from wht_hto.dynamics.modal_transient_adjoint import (
    ModalTransientAdjointConfig,
    ModalTransientAdjointResult,
    evaluate_modal_transient_objective_and_grad,
    newmark_modal_adjoint_backward,
)
from wht_hto.dynamics.spacetime_pgd_solver import (
    SeparatedMassOperator3D,
    SpaceTimePGDConfig,
    SpaceTimePGDSolution,
    SpaceTimeSlabResult,
    build_separated_mass_operator,
    decompose_dense_spacetime_load,
    decompose_spacetime_load,
    solve_spacetime_pgd_3d,
    solve_spacetime_pgd_slab,
)
from wht_hto.dynamics.transient_newmark import compute_modal_frf
from wht_hto.examples_catalog import MODEL_CATALOG, build_problem_from_preset, list_models
from wht_hto.geometry import (
    RobotHubLinkGeometry,
    UnstructuredMesh3D,
    VoxelizationResult,
    build_robot_hub_link_geometry,
    compute_surface_subcell_volume_fractions,
    export_unstructured_to_mdpa,
    load_surface_mesh,
    load_unstructured_mesh,
    parse_surface_mesh_bytes,
    voxelize_sdf_fn,
    voxelize_surface_triangles,
    voxelize_unstructured_mesh,
)
from wht_hto.geometry.mesh_model import (
    HexFormulation,
    unit_h8_b_bar_stiffness_and_stress,
    unit_h8_q1m6_stiffness_and_stress,
)
from wht_hto.kratos_adapter import (
    KratosModalResult,
    KratosStaticResult,
    KratosTransientResult,
    run_kratos_unstructured_static_verification,
)
from wht_hto.kratos_adapter.kratos_opt_runner import (
    KratosOnlyOptimizationResult,
    compute_topology_iou,
    run_kratos_only_case,
    run_kratos_polish_step,
)
from wht_hto.kratos_adapter.mdpa_bridge import is_kratos_available
from wht_hto.loadcases import (
    DynamicMBDLoadCase,
    EnforcedMotionLoadCase,
    ForceLoadCase,
    LoadCaseSet,
)
from wht_hto.mbd.inertia_loads import (
    InertiaReliefResult,
    build_rigid_body_modes_3d,
    compute_dalembert_sensitivity_u_dot_df,
    compute_inertia_relief_loads,
    solve_inertia_relief_static,
)
from wht_hto.mbd.locomotion_profiles import generate_default_70kg_profiles
from wht_hto.optimization.esl_to_pipeline import OuterESLCycleRecord
from wht_hto.optimization.ipopt_optimizer import HAS_IPOPT, IPOPTOptimizer
from wht_hto.optimization.manufacturing_filters import (
    apply_radial_draw_3d,
    apply_split_draw_3d,
    compute_maxdim_penalty_with_grad,
)
from wht_hto.optimization.nlopt_optimizer import NLoptMMAOptimizer
from wht_hto.optimization.parametric_to_surrogate import ParametricTOSurrogate
from wht_hto.optimization.regularization import (
    HelmholtzFilter3D,
    RegularizationConfig,
    compute_grayness_mnd,
    heaviside_project_with_deriv,
    robust_three_field_projections,
)
from wht_hto.optimization.responses import (
    compute_element_von_mises_3d,
    evaluate_eigenfreq_constraint,
    evaluate_pnorm_stress_constraint,
)
from wht_hto.optimization.warm_start_bank import WarmStartBank, extract_motion_feature_vector
from wht_hto.solvers.buckling_solver import (
    LinearBucklingResult,
    assemble_geometric_stiffness_hex8,
    assemble_geometric_stiffness_unstructured,
    solve_linear_buckling_chidenn,
    solve_linear_buckling_structured,
    solve_linear_buckling_unstructured,
)
from wht_hto.solvers.chidenn_1d_basis import eval_chidenn_1d_weights
from wht_hto.solvers.chidenn_td_solver import (
    PGD_PRESETS,
    CHiDeNNTDSolver3D,
    PGDSolution3D,
    SeparatedOperator3D,
    decompose_load_vector_3d,
    elastic_bilinear_3x3,
    resolve_pgd_preset,
    solve_hybrid_pgd_pcg,
    solve_pgd_separated_3d,
    solve_pure_pgd_als,
)
from wht_hto.solvers.direct_solver import DirectSparseFactor, factorize_sparse, is_pardiso_available
from wht_hto.solvers.gmg_preconditioner import GeometricMultigridPreconditioner3D, GMGConfig
from wht_hto.solvers.greedy_rb_surrogate import (
    GreedyRBHistoryEntry,
    GreedyRBSurrogate,
    OnTheFlyRBSpace,
    fit_greedy_rb,
)
from wht_hto.solvers.hidenn_fem_solver import HiDeNNFEMSolver3D, RAdaptivityResult
from wht_hto.solvers.itd_sdf_blending import (
    ITDBlendingField,
    ITDParametricSurrogate,
    build_itd_blending_from_fixed_dofs,
    compute_subcell_volume_fractions,
    solve_itd_blended_pcg,
    solve_itd_pure_pgd_als,
    solve_parametric_itd_4d,
)
from wht_hto.solvers.node_morphing_td import (
    MorphedGrid1D,
    build_morphed_operator_from_field,
    build_morphed_separated_operator,
    evaluate_separated_strain_energy,
    solve_morphed_pgd_displacement,
)
from wht_hto.solvers.nonneg_cp_hals import adaptive_nonneg_cp_hals_3d
from wht_hto.solvers.parametric_chidenn_td import (
    AffineLoadTerm4D,
    AffineTerm4D,
    AffineTerm5D,
    ParametricFRFSolution4D,
    ParametricSolution4D,
    ParametricSolution5D,
    solve_parametric_chidenn_td_4d,
    solve_parametric_chidenn_td_5d,
    solve_parametric_frf_4d,
)
from wht_hto.solvers.predict_and_correct import PredictCorrectResult, predict_and_correct_pcg
from wht_hto.solvers.rom_inn_surrogate import (
    INNTDParametricSurrogate,
    LinearSuperpositionEvaluator,
    PODReducedOrderModel,
    compute_break_even_calls,
    compute_relative_residual,
)
from wht_hto.solvers.smart_router import (
    AUTO_HIDENN_PCG_MIN_DOF,
    AUTO_HIDENN_PCG_MIN_DOF_PARDISO,
    SmartSolverPlan,
    resolve_smart_solver_plan,
)
from wht_hto.solvers.solver_advisor import (
    HardwareProfile,
    SolverCandidate,
    SolverRecommendationReport,
    estimate_solver_memory_mb,
    probe_hardware_profile,
    recommend_solvers,
)
from wht_hto.studio_track_compare import (
    build_parametric_studio_problem,
    build_track_compare_preview,
    run_studio_track_comparison,
)
from wht_hto.verification.full_transient_audit import (
    FullTransientAuditResult,
    PerformanceComparison,
    run_full_transient_audit,
)
from wht_hto.verification.mesh_convergence import (
    MeshConvergenceLevel,
    MeshConvergenceReport,
    run_mesh_convergence_study,
)
from wht_hto.verification.static_vs_dynamic import StaticVsDynamicProof, run_static_vs_dynamic_kratos_proof
from wht_hto.visualization.benchmark_dashboard import (
    BenchmarkDashboardBuilder,
    TopologyPanelSpec,
    configure_matplotlib_korean,
)
from wht_hto.visualization.benchmark_report_html import (
    BenchmarkHtmlReportBuilder,
    BenchmarkReportSpec,
    FigureCard,
    QaItem,
)
from wht_hto.visualization.solid_voxel_plot import (
    DEFAULT_CMAP_NAME,
    register_pasteljet_colormap,
)
from wht_hto.visualization.vtk_stl_exporter import (
    export_structured_stl,
    extract_voxel_surface_mesh,
)

__version__ = "3.0.0"

__all__ = [
    "AUTO_HIDENN_PCG_MIN_DOF",
    "AUTO_HIDENN_PCG_MIN_DOF_PARDISO",
    "DEFAULT_CMAP_NAME",
    "HAS_IPOPT",
    "MODEL_CATALOG",
    "PGD_PRESETS",
    "AffineLoadTerm4D",
    "AffineTerm4D",
    "AffineTerm5D",
    "BenchmarkDashboardBuilder",
    "BenchmarkHtmlReportBuilder",
    "BenchmarkReportSpec",
    "CHiDeNNTDSolver3D",
    "ComputeConfig",
    "CraigBamptonReductionResult",
    "DesignProblem",
    "DirectSparseFactor",
    "DirectTransientAdjointConfig",
    "DirectTransientAdjointResult",
    "DynamicMBDLoadCase",
    "EnforcedMotionLoadCase",
    "FigureCard",
    "ForceLoadCase",
    "FrameworkConfig",
    "FullTransientAuditResult",
    "GMGConfig",
    "GeometricMultigridPreconditioner3D",
    "GreedyRBHistoryEntry",
    "GreedyRBSurrogate",
    "HardwareProfile",
    "HelmholtzFilter3D",
    "HexFormulation",
    "HiDeNNFEMSolver3D",
    "INNTDParametricSurrogate",
    "IPOPTOptimizer",
    "ITDBlendingField",
    "ITDParametricSurrogate",
    "InertiaReliefResult",
    "KratosModalResult",
    "KratosOnlyOptimizationResult",
    "KratosStaticResult",
    "KratosTransientResult",
    "KratosVerificationReport",
    "LinearBucklingResult",
    "LinearSuperpositionEvaluator",
    "LoadCaseSet",
    "ManufacturingConfig",
    "MaterialConfig",
    "MeshConvergenceLevel",
    "MeshConvergenceReport",
    "ModalESLExtraction",
    "ModalTransientAdjointConfig",
    "ModalTransientAdjointResult",
    "MorphedGrid1D",
    "NLoptMMAOptimizer",
    "OnTheFlyRBSpace",
    "OptimizationConfig",
    "OptimizationResult",
    "OuterESLCycleRecord",
    "PGDSolution3D",
    "PODReducedOrderModel",
    "ParametricFRFSolution4D",
    "ParametricSolution4D",
    "ParametricSolution5D",
    "ParametricTOSurrogate",
    "PerformanceComparison",
    "PredictCorrectResult",
    "QaItem",
    "RAdaptivityResult",
    "RegularizationConfig",
    "RobotHubLinkGeometry",
    "SeparatedMassOperator3D",
    "SeparatedModalResult",
    "SeparatedOperator3D",
    "SmartSolverPlan",
    "SolverCandidate",
    "SolverConfig",
    "SolverRecommendationReport",
    "SpaceTimePGDConfig",
    "SpaceTimePGDSolution",
    "SpaceTimeSlabResult",
    "StaticVsDynamicProof",
    "TopologyPanelSpec",
    "UnstructuredMesh3D",
    "VerificationConfig",
    "VoxelizationResult",
    "WarmStartBank",
    "adaptive_nonneg_cp_hals_3d",
    "apply_radial_draw_3d",
    "apply_split_draw_3d",
    "assemble_geometric_stiffness_hex8",
    "assemble_geometric_stiffness_unstructured",
    "build_craig_bampton_cms",
    "build_itd_blending_from_fixed_dofs",
    "build_morphed_operator_from_field",
    "build_morphed_separated_operator",
    "build_parametric_studio_problem",
    "build_problem_from_preset",
    "build_rigid_body_modes_3d",
    "build_robot_hub_link_geometry",
    "build_separated_mass_operator",
    "build_track_compare_preview",
    "compute_break_even_calls",
    "compute_dalembert_sensitivity_u_dot_df",
    "compute_element_von_mises_3d",
    "compute_grayness_mnd",
    "compute_inertia_relief_loads",
    "compute_maxdim_penalty_with_grad",
    "compute_modal_frf",
    "compute_relative_residual",
    "compute_subcell_volume_fractions",
    "compute_surface_subcell_volume_fractions",
    "compute_topology_iou",
    "configure_matplotlib_korean",
    "decompose_dense_spacetime_load",
    "decompose_load_vector_3d",
    "decompose_spacetime_load",
    "elastic_bilinear_3x3",
    "estimate_solver_memory_mb",
    "eval_chidenn_1d_weights",
    "evaluate_direct_transient_objective_and_grad",
    "evaluate_eigenfreq_constraint",
    "evaluate_modal_transient_objective_and_grad",
    "evaluate_pnorm_stress_constraint",
    "evaluate_separated_strain_energy",
    "export_structured_stl",
    "export_unstructured_to_mdpa",
    "extract_motion_feature_vector",
    "extract_voxel_surface_mesh",
    "factorize_sparse",
    "fit_greedy_rb",
    "generate_default_70kg_profiles",
    "heaviside_project_with_deriv",
    "is_kratos_available",
    "is_pardiso_available",
    "list_models",
    "load_config",
    "load_surface_mesh",
    "load_unstructured_mesh",
    "newmark_modal_adjoint_backward",
    "parse_surface_mesh_bytes",
    "predict_and_correct_pcg",
    "probe_hardware_profile",
    "recommend_solvers",
    "register_pasteljet_colormap",
    "resolve_pgd_preset",
    "resolve_smart_solver_plan",
    "revolve_schedule",
    "robust_three_field_projections",
    "run_full_transient_audit",
    "run_kratos_only_case",
    "run_kratos_polish_step",
    "run_kratos_unstructured_static_verification",
    "run_mesh_convergence_study",
    "run_static_vs_dynamic_kratos_proof",
    "run_studio_track_comparison",
    "solve_1d_beam_modal_upper_bound",
    "solve_3d_separated_td_eigenmodes",
    "solve_full_fem_eigenmodes",
    "solve_hybrid_pgd_pcg",
    "solve_inertia_relief_static",
    "solve_itd_blended_pcg",
    "solve_itd_pure_pgd_als",
    "solve_linear_buckling_chidenn",
    "solve_linear_buckling_structured",
    "solve_linear_buckling_unstructured",
    "solve_morphed_pgd_displacement",
    "solve_parametric_chidenn_td_4d",
    "solve_parametric_chidenn_td_5d",
    "solve_parametric_frf_4d",
    "solve_parametric_itd_4d",
    "solve_pgd_separated_3d",
    "solve_pure_pgd_als",
    "solve_spacetime_pgd_3d",
    "solve_spacetime_pgd_slab",
    "unit_h8_b_bar_stiffness_and_stress",
    "unit_h8_q1m6_stiffness_and_stress",
    "voxelize_sdf_fn",
    "voxelize_surface_triangles",
    "voxelize_unstructured_mesh",
]
