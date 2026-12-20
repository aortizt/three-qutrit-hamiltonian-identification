/-
  OpenMath OS PRA r03 audit — Lean 4 core algebra checks (date: 2026-12-16).

  Kernel-checked here:
  * the 3×3 root-of-unity double-commutator witness giving the r03 2/3 slope
    on the span{|012>, |112>, |212>} (B = J/3, A entries ω^{b-a}/3, D=diag(0,3,3));
  * the abstract P3 fiber criterion and two-point minimax/midpoint lemmas
    (contributed by Ultramath member m4 and rechecked here);
  * the conditional two-time ring identity T=UK, K K^+=1 => T K^+=U;
  * an integer-determinant modular-nonvanishing interface.

  NOT kernel-checked here: the 1296×441 modular Jacobians/minors and their
  characteristic-zero localization argument. Those are external exact
  computer-assisted certificates in this folder and are reported separately.
-/
import Mathlib

set_option linter.unusedSimpArgs false

open Matrix

namespace OMOSPRA

noncomputable section

/-! ## Primitive cube root of unity and the 2/3 slope witness -/

def w : ℂ := ⟨-1/2, Real.sqrt 3 / 2⟩

theorem w_sq_add_one : w ^ 2 + w + 1 = 0 := by
  have h3 : (Real.sqrt 3) ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  simp only [w, Complex.ext_iff, Complex.add_re, Complex.add_im, Complex.mul_re, Complex.mul_im,
    Complex.one_re, Complex.one_im, Complex.zero_re, Complex.zero_im, pow_two]
  constructor <;> nlinarith

theorem w_sq : w ^ 2 = -1 - w := by linear_combination w_sq_add_one

/-- B = |f_0><f_0| restricted to span{|012>, |112>, |212>}: all entries 1/3. -/
def B3 : Matrix (Fin 3) (Fin 3) ℂ := !![1/3, 1/3, 1/3; 1/3, 1/3, 1/3; 1/3, 1/3, 1/3]

/-- D = diag(0,3,3) on the same three states. -/
def D3 : Matrix (Fin 3) (Fin 3) ℂ := !![0, 0, 0; 0, 3, 0; 0, 0, 3]

/-- A = n_0(1) on span{|012>, |112>, |212>}: entries ω^{b-a}/3. -/
def A3 : Matrix (Fin 3) (Fin 3) ℂ :=
  !![1/3, w/3, w^2/3; w^2/3, 1/3, w/3; w/3, w^2/3, 1/3]

/-- Exact 3×3 double commutator for the r03 2/3 derivative gap. -/
theorem r03_neg_double_comm :
    -(B3 * (D3 * A3 - A3 * D3) - (D3 * A3 - A3 * D3) * B3)
      = !![(2/3 : ℂ), -w^2/3, -w/3; -w/3, -1/3, 2*w^2/3; -w^2/3, 2*w/3, -1/3] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [B3, D3, A3, Matrix.mul_apply, Fin.sum_univ_three] <;>
    field_simp <;> ring_nf <;> (try rw [w_sq]) <;> (try ring)

/-- The (0,0) entry is 2/3, matching -<012|[B,[D,A]]|012>. -/
theorem r03_slope_entry :
    (-(B3 * (D3 * A3 - A3 * D3) - (D3 * A3 - A3 * D3) * B3)) 0 0 = 2/3 := by
  rw [r03_neg_double_comm]
  simp [Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons, Matrix.empty_val',
    Matrix.cons_val_fin_one]

/-! ## Abstract P3 fiber criterion and two-point minimax lemmas -/

variable {X Z V : Type*}

/-- A predictor exists on the observation space iff the target is constant on
every measurement fiber. -/
theorem exists_predictor_iff_fiber_constant [Nonempty V]
    (R : X → Z) (F : X → V) :
    (∃ P : Z → V, F = P ∘ R) ↔
      ∀ x x' : X, R x = R x' → F x = F x' := by
  classical
  constructor
  · rintro ⟨P, hP⟩ x x' hxx'
    have hx := congrFun hP x
    have hx' := congrFun hP x'
    simp only [Function.comp_apply] at hx hx'
    rw [hx, hx', hxx']
  · intro h
    let P : Z → V := fun z =>
      if hz : ∃ x, R x = z then F (Classical.choose hz)
      else Classical.arbitrary V
    refine ⟨P, ?_⟩
    funext x
    simp only [Function.comp_apply, P]
    rw [dif_pos ⟨x, rfl⟩]
    apply h
    exact (Classical.choose_spec (show ∃ y, R y = R x from ⟨x, rfl⟩)).symm

/-- Half-separation lower bound for any two points in one fiber, in any norm. -/
theorem two_point_fiber_minimax {V : Type*} [NormedAddCommGroup V]
    (R : X → Z) (F : X → V) (x x' : X) (_hxx' : R x = R x') (v : V) :
    ‖F x - F x'‖ / 2 ≤ max ‖F x - v‖ ‖F x' - v‖ := by
  have htriangle : ‖F x - F x'‖ ≤ ‖F x - v‖ + ‖F x' - v‖ := by
    calc
      ‖F x - F x'‖ = ‖(F x - v) - (F x' - v)‖ := by congr 1; abel
      _ ≤ ‖F x - v‖ + ‖F x' - v‖ := norm_sub_le _ _
  have hmax : ‖F x - v‖ + ‖F x' - v‖ ≤
      2 * max ‖F x - v‖ ‖F x' - v‖ := by
    exact add_le_add (le_max_left _ _) (le_max_right _ _) |>.trans_eq (by ring)
  linarith

/-- Midpoint sharpness of the two-point bound in any normed real vector space. -/
theorem two_point_midpoint_attains {V : Type*} [NormedAddCommGroup V]
    [NormedSpace ℝ V] (a b : V) :
    max ‖a - ((2 : ℝ)⁻¹ • (a + b))‖ ‖b - ((2 : ℝ)⁻¹ • (a + b))‖ =
      ‖a - b‖ / 2 := by
  have ha : a - (2 : ℝ)⁻¹ • (a + b) = (2 : ℝ)⁻¹ • (a - b) := by module
  have hb : b - (2 : ℝ)⁻¹ • (a + b) = (2 : ℝ)⁻¹ • (b - a) := by module
  rw [ha, hb, norm_smul, norm_smul, norm_sub_rev b a]
  norm_num
  ring

/-! ## Conditional two-time algebra and modular-minor interface -/

/-- Conditional ring form of U = T K^+: if T = U K and K is a right inverse
of K^+, then T K^+ = U. The matrix dimensions and Moore-Penrose hypotheses are
checked externally in the report. -/
theorem two_time_ring_identity {R : Type*} [Ring R] (U K Kp T : R)
    (hT : T = U * K) (hKK : K * Kp = 1) : T * Kp = U := by
  rw [hT, mul_assoc, hKK, mul_one]

/-- Interface: a nonzero determinant modulo p of an integral square submatrix
certifies a nonzero integer determinant (and hence rank over ℚ). -/
theorem integral_minor_witness_det_ne_zero {n p : ℕ} [Fact p.Prime]
    (A : Matrix (Fin n) (Fin n) ℤ)
    (h : ((Matrix.det A : ℤ) : ZMod p) ≠ 0) : Matrix.det A ≠ 0 := by
  intro hzero
  apply h
  rw [hzero]
  simp

end

end OMOSPRA

#print axioms OMOSPRA.w_sq_add_one
#print axioms OMOSPRA.r03_neg_double_comm
#print axioms OMOSPRA.r03_slope_entry
#print axioms OMOSPRA.exists_predictor_iff_fiber_constant
#print axioms OMOSPRA.two_point_fiber_minimax
#print axioms OMOSPRA.two_point_midpoint_attains
#print axioms OMOSPRA.two_time_ring_identity
#print axioms OMOSPRA.integral_minor_witness_det_ne_zero
