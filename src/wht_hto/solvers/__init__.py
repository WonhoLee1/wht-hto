from wht_hto.solvers.chidenn_1d_basis import build_1d_element_basis, eval_chidenn_1d_weights
from wht_hto.solvers.chidenn_td_solver import (
    CHiDeNNTDSolver3D,
    PGDSolution3D,
    SeparatedOperator3D,
    decompose_load_vector_3d,
    solve_pgd_separated_3d,
)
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
    solve_parametric_itd_4d,
)
from wht_hto.solvers.node_morphing_td import (
    MorphedGrid1D,
    MorphedSeparatedOperator3D,
    build_morphed_operator_from_field,
    build_morphed_separated_operator,
    evaluate_separated_strain_energy,
    morphed_operator_to_separated,
    solve_morphed_pgd_displacement,
)
from wht_hto.solvers.nonneg_cp_hals import adaptive_nonneg_cp_hals_3d, nonneg_cp_hals_3d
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

__all__ = [
    "AffineLoadTerm4D",
    "AffineTerm4D",
    "AffineTerm5D",
    "CHiDeNNTDSolver3D",
    "GreedyRBHistoryEntry",
    "GreedyRBSurrogate",
    "HiDeNNFEMSolver3D",
    "INNTDParametricSurrogate",
    "ITDBlendingField",
    "ITDParametricSurrogate",
    "LinearSuperpositionEvaluator",
    "MorphedGrid1D",
    "MorphedSeparatedOperator3D",
    "OnTheFlyRBSpace",
    "PGDSolution3D",
    "PODReducedOrderModel",
    "ParametricFRFSolution4D",
    "ParametricSolution4D",
    "ParametricSolution5D",
    "PredictCorrectResult",
    "RAdaptivityResult",
    "SeparatedOperator3D",
    "adaptive_nonneg_cp_hals_3d",
    "build_1d_element_basis",
    "build_itd_blending_from_fixed_dofs",
    "build_morphed_operator_from_field",
    "build_morphed_separated_operator",
    "compute_break_even_calls",
    "compute_relative_residual",
    "compute_subcell_volume_fractions",
    "decompose_load_vector_3d",
    "eval_chidenn_1d_weights",
    "evaluate_separated_strain_energy",
    "fit_greedy_rb",
    "morphed_operator_to_separated",
    "nonneg_cp_hals_3d",
    "predict_and_correct_pcg",
    "solve_itd_blended_pcg",
    "solve_morphed_pgd_displacement",
    "solve_parametric_chidenn_td_4d",
    "solve_parametric_chidenn_td_5d",
    "solve_parametric_frf_4d",
    "solve_parametric_itd_4d",
    "solve_pgd_separated_3d",
]
