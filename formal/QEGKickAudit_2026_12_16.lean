import Mathlib

/-!
# Exact projector-kick algebra for QEG PRA r03

This file kernel-checks the finite-dimensional operator identities underlying
Eq. (double) of the manuscript.  No numerical approximation is used.
-/

open Matrix
open scoped ComplexConjugate

namespace QEG

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- The polynomial form of a kick, with `z = exp(-i s α) - 1`. -/
def kick (z : ℂ) (B : Matrix n n ℂ) : Matrix n n ℂ := 1 + z • B

/-- Exponential of a scalar multiple of a projector.  The positive-power
and zero-power tails are summable by the exponential-series theorem. -/
lemma exp_projector (a : ℂ) {B : Matrix n n ℂ} (hB2 : B * B = B) :
    NormedSpace.exp (a • B) = kick (Complex.exp a - 1) B := by
  let c : ℕ → ℂ := fun k => (k.factorial : ℂ)⁻¹
  let f : ℕ → ℂ := fun k => c k * a ^ k
  have hIdem : IsIdempotentElem B := hB2
  have hf : Summable f := by
    simpa only [f, c, NormedSpace.expSeries_apply_eq, smul_eq_mul] using
      (NormedSpace.expSeries_summable (𝕂 := ℂ) a)
  have hft : Summable (fun k => f (k + 1)) := (summable_nat_add_iff 1).2 hf
  have hmt : Summable (fun k => f (k + 1) • B ^ (k + 1)) := by
    simpa only [hIdem.pow_succ_eq] using hft.smul_const B
  have hexp : Complex.exp a = ∑' k, f k := by
    rw [Complex.exp_eq_exp_ℂ]
    have h := congrFun (NormedSpace.exp_eq_tsum ℂ (𝔸 := ℂ)) a
    simpa only [f, c, smul_eq_mul] using h
  unfold kick
  calc
    NormedSpace.exp (a • B) = ∑' k, c k • (a • B) ^ k :=
      congrFun (NormedSpace.exp_eq_tsum ℂ) (a • B)
    _ = ∑' k, f k • B ^ k := by
      apply tsum_congr
      intro k
      simp only [f, smul_pow, smul_smul]
    _ = f 0 • B ^ 0 + ∑' k, f (k + 1) • B ^ (k + 1) := tsum_eq_zero_add' hmt
    _ = 1 + (∑' k, f (k + 1)) • B := by
      simp only [hIdem.pow_succ_eq, pow_zero, f, c, Nat.factorial_zero,
        Nat.cast_one, inv_one, pow_zero, mul_one, one_smul]
      rw [hft.tsum_smul_const B]
    _ = 1 + (Complex.exp a - 1) • B := by
      have hs := tsum_eq_zero_add' hft
      rw [hexp, hs]
      simp only [f, c, Nat.factorial_zero, Nat.cast_one, inv_one, pow_zero,
        mul_one]
      module

/-- The Heisenberg observable after a polynomial kick. -/
def kickedObservable (z : ℂ) (A B : Matrix n n ℂ) : Matrix n n ℂ :=
  (kick z B)ᴴ * A * kick z B

/-- Commutator, with the manuscript's ordering. -/
def comm (B A : Matrix n n ℂ) : Matrix n n ℂ := B * A - A * B

/-- `phase σ α = cos α - 1 - i σ sin α`; for `σ = ±1` this is
`exp(-i σ α) - 1`. -/
noncomputable def phase (σ α : ℝ) : ℂ :=
  ((Real.cos α - 1 : ℝ) : ℂ) - ((σ * Real.sin α : ℝ) : ℂ) * Complex.I

lemma star_phase (σ α : ℝ) : star (phase σ α) = phase (-σ) α := by
  apply Complex.ext <;> simp [phase]

lemma phase_neg_one (α : ℝ) : phase (-1) α =
    ((Real.cos α - 1 : ℝ) : ℂ) + ((Real.sin α : ℝ) : ℂ) * Complex.I := by
  simp [phase]

lemma phase_mul_star_phase (σ α : ℝ) (hσ : σ ^ 2 = 1) :
    star (phase σ α) * phase σ α = ((2 * (1 - Real.cos α) : ℝ) : ℂ) := by
  rw [star_phase]
  apply Complex.ext
  · simp only [phase, Complex.mul_re, Complex.mul_im, Complex.sub_re, Complex.sub_im,
      map_sub, map_mul, map_neg, Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im]
    nlinarith [Real.sin_sq_add_cos_sq α]
  · simp only [phase, Complex.mul_re, Complex.mul_im, Complex.sub_re, Complex.sub_im,
      map_sub, map_mul, map_neg, Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im]
    ring

lemma kick_dag (z : ℂ) {B : Matrix n n ℂ} (hB : Bᴴ = B) :
    (kick z B)ᴴ = 1 + (star z) • B := by
  simp [kick, hB]

/-- Exact conjugation by `I + zB`; no truncation or idempotence is needed
at this algebraic step. -/
lemma kickedObservable_expand (z : ℂ) {A B : Matrix n n ℂ}
    (hB : Bᴴ = B) :
    kickedObservable z A B =
      A + z • (A * B) + (star z) • (B * A) + (star z * z) • (B * A * B) := by
  rw [kickedObservable, kick_dag z hB]
  simp only [kick, add_mul, mul_add, one_mul, mul_one, smul_mul_assoc,
    mul_smul_comm, Matrix.smul_mul, smul_smul]
  module

/-- Unnormalized odd identity, valid at every real angle, including all
integer multiples of `π`. -/
lemma odd_numerator (α : ℝ) {A B : Matrix n n ℂ} (hB : Bᴴ = B) :
    kickedObservable (phase 1 α) A B - kickedObservable (phase (-1) α) A B =
      (2 * (Real.sin α : ℂ) * Complex.I) • comm B A := by
  rw [kickedObservable_expand, kickedObservable_expand _ hB]
  · rw [phase_mul_star_phase 1 α (by norm_num),
      phase_mul_star_phase (-1) α (by norm_num)]
    rw [star_phase, star_phase]
    simp only [neg_neg]
    simp only [phase, one_mul, neg_mul, neg_one_mul]
    push_cast
    simp only [← Complex.ofReal_cos, ← Complex.ofReal_sin]
    simp only [comm]
    module
  · exact hB

/-- The manuscript's normalized odd observable, with the exact denominator
hypothesis that is necessary at `α = 0, π` and their multiples. -/
lemma odd_normalized (α : ℝ) (hsin : Real.sin α ≠ 0)
    {A B : Matrix n n ℂ} (hB : Bᴴ = B) :
    (2 * (Real.sin α : ℂ))⁻¹ •
        (kickedObservable (phase 1 α) A B - kickedObservable (phase (-1) α) A B) =
      Complex.I • comm B A := by
  rw [odd_numerator α hB, smul_smul]
  have hc : (2 * (Real.sin α : ℂ)) ≠ 0 := by
    exact mul_ne_zero (by norm_num) (Complex.ofReal_ne_zero.mpr hsin)
  rw [inv_mul_cancel_left₀ hc]

lemma double_comm_of_projector {A B : Matrix n n ℂ} (hB2 : B * B = B) :
    comm B (comm B A) = B * A + A * B - ((B * A * B) + (B * A * B)) := by
  have hleft : B * (B * A) = B * A := by
    rw [← Matrix.mul_assoc, hB2]
  have hright : (A * B) * B = A * B := by
    rw [Matrix.mul_assoc, hB2]
  simp only [comm, mul_sub, sub_mul]
  rw [hleft, hright]
  simp only [Matrix.mul_assoc]
  abel

/-- Unnormalized mean identity. Idempotence is needed only when rewriting
the result as a double commutator. -/
lemma mean_observable (α : ℝ) {A B : Matrix n n ℂ}
    (hB : Bᴴ = B) (hB2 : B * B = B) :
    (2 : ℂ)⁻¹ •
        (kickedObservable (phase 1 α) A B + kickedObservable (phase (-1) α) A B) =
      A - ((1 - Real.cos α : ℝ) : ℂ) • comm B (comm B A) := by
  rw [kickedObservable_expand, kickedObservable_expand _ hB]
  · rw [phase_mul_star_phase 1 α (by norm_num),
      phase_mul_star_phase (-1) α (by norm_num)]
    rw [star_phase, star_phase]
    simp only [neg_neg]
    simp only [phase, one_mul, neg_mul, neg_one_mul]
    push_cast
    simp only [← Complex.ofReal_cos, ← Complex.ofReal_sin]
    rw [double_comm_of_projector hB2]
    module
  · exact hB

/-- Normalized mean correction. This remains meaningful at odd multiples
of `π`, where `1 - cos α = 2`, but not at even multiples. -/
lemma mean_normalized (α : ℝ) (hcos : (1 : ℝ) - Real.cos α ≠ 0)
    {A B : Matrix n n ℂ} (hB : Bᴴ = B) (hB2 : B * B = B) :
    (((1 - Real.cos α : ℝ) : ℂ))⁻¹ •
        ((2 : ℂ)⁻¹ •
          (kickedObservable (phase 1 α) A B + kickedObservable (phase (-1) α) A B) - A) =
      -comm B (comm B A) := by
  rw [mean_observable α hB hB2]
  have hc : (((1 - Real.cos α : ℝ) : ℂ)) ≠ 0 := Complex.ofReal_ne_zero.mpr hcos
  have hsub : A - (((1 - Real.cos α : ℝ) : ℂ)) • comm B (comm B A) - A =
      -((((1 - Real.cos α : ℝ) : ℂ)) • comm B (comm B A)) := by abel
  rw [hsub, smul_neg, smul_smul, inv_mul_cancel₀ hc, one_smul]

/-- Trace form of the normalized odd identity for any matrix `ρ`; no
positivity or normalization of `ρ` is required for the algebra. -/
lemma odd_trace_normalized (α : ℝ) (hsin : Real.sin α ≠ 0)
    {ρ A B : Matrix n n ℂ} (hB : Bᴴ = B) :
    (2 * (Real.sin α : ℂ))⁻¹ •
        (Matrix.trace (ρ * kickedObservable (phase 1 α) A B) -
         Matrix.trace (ρ * kickedObservable (phase (-1) α) A B)) =
      Complex.I • Matrix.trace (ρ * comm B A) := by
  rw [← Matrix.trace_sub, ← Matrix.mul_sub]
  rw [← Matrix.trace_smul]
  rw [← Matrix.mul_smul]
  rw [odd_normalized α hsin hB, Matrix.mul_smul, Matrix.trace_smul]

/-- At every integer multiple of `π`, the raw odd numerator vanishes;
the displayed normalized odd quotient is therefore a `0/0` expression in
ordinary mathematics and is not covered by `odd_normalized`. -/
lemma odd_numerator_int_mul_pi (k : ℤ) {A B : Matrix n n ℂ} (hB : Bᴴ = B) :
    kickedObservable (phase 1 ((k : ℝ) * Real.pi)) A B -
      kickedObservable (phase (-1) ((k : ℝ) * Real.pi)) A B = 0 := by
  rw [odd_numerator _ hB, Real.sin_int_mul_pi]
  simp

/-- Exact mean at integer multiples of `π`, including the alternating sign. -/
lemma mean_int_mul_pi (k : ℤ) {A B : Matrix n n ℂ}
    (hB : Bᴴ = B) (hB2 : B * B = B) :
    (2 : ℂ)⁻¹ •
      (kickedObservable (phase 1 ((k : ℝ) * Real.pi)) A B +
       kickedObservable (phase (-1) ((k : ℝ) * Real.pi)) A B) =
    A - (((1 : ℝ) - (-1 : ℝ) ^ k : ℝ) : ℂ) • comm B (comm B A) := by
  rw [mean_observable _ hB hB2, Real.cos_int_mul_pi]

lemma mean_zero {A B : Matrix n n ℂ} (hB : Bᴴ = B) (hB2 : B * B = B) :
    (2 : ℂ)⁻¹ •
      (kickedObservable (phase 1 0) A B + kickedObservable (phase (-1) 0) A B) = A := by
  rw [mean_observable 0 hB hB2]
  simp

lemma mean_pi {A B : Matrix n n ℂ} (hB : Bᴴ = B) (hB2 : B * B = B) :
    (2 : ℂ)⁻¹ •
      (kickedObservable (phase 1 Real.pi) A B +
       kickedObservable (phase (-1) Real.pi) A B) =
      A - (2 : ℂ) • comm B (comm B A) := by
  rw [mean_observable Real.pi hB hB2]
  norm_num

/-- Scalar-angle interface for the plus sign. -/
lemma phase_one_eq_exp (α : ℝ) :
    phase 1 α = Complex.exp (-(α : ℂ) * Complex.I) - 1 := by
  rw [Complex.exp_mul_I, Complex.cos_neg, Complex.sin_neg]
  rw [← Complex.ofReal_cos, ← Complex.ofReal_sin]
  simp only [phase, one_mul]
  push_cast
  ring

/-- Scalar-angle interface for the minus sign. -/
lemma phase_neg_one_eq_exp (α : ℝ) :
    phase (-1) α = Complex.exp ((α : ℂ) * Complex.I) - 1 := by
  rw [Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
  simp only [phase, neg_mul, one_mul, neg_one_mul]
  push_cast
  ring

lemma exp_kick_plus (α : ℝ) {B : Matrix n n ℂ} (hB2 : B * B = B) :
    NormedSpace.exp ((-(α : ℂ) * Complex.I) • B) = kick (phase 1 α) B := by
  rw [exp_projector _ hB2, phase_one_eq_exp]

lemma exp_kick_minus (α : ℝ) {B : Matrix n n ℂ} (hB2 : B * B = B) :
    NormedSpace.exp (((α : ℂ) * Complex.I) • B) = kick (phase (-1) α) B := by
  rw [exp_projector _ hB2, phase_neg_one_eq_exp]

lemma phase_int_mul_pi (k : ℤ) :
    phase 1 ((k : ℝ) * Real.pi) = phase (-1) ((k : ℝ) * Real.pi) := by
  simp [phase, Real.sin_int_mul_pi]

lemma mean_trace (α : ℝ) {ρ A B : Matrix n n ℂ}
    (hB : Bᴴ = B) (hB2 : B * B = B) :
    (2 : ℂ)⁻¹ •
      (Matrix.trace (ρ * kickedObservable (phase 1 α) A B) +
       Matrix.trace (ρ * kickedObservable (phase (-1) α) A B)) =
    Matrix.trace (ρ * A) - ((1 - Real.cos α : ℝ) : ℂ) •
      Matrix.trace (ρ * comm B (comm B A)) := by
  have h := congrArg (fun O : Matrix n n ℂ => Matrix.trace (ρ * O))
    (mean_observable α hB hB2 (A := A))
  simpa only [Matrix.mul_add, Matrix.mul_sub, Matrix.trace_add, Matrix.trace_sub,
    Matrix.mul_smul, Matrix.trace_smul] using h

end QEG
