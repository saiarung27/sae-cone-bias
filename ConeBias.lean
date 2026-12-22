import Mathlib

/-!
# Reconstruction alone cannot fix the angle between two nonnegative features

Two true features `u`, `v` are unit vectors with `c = ⟪u, v⟫`, `0 ≤ c`.
Data are `a • u + b • v` with `a, b ≥ 0` (features only fire positively).
-/

open RealInnerProductSpace

namespace ConeBias

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The part of `u` orthogonal to `v`, rescaled to unit length (when `⟪u,v⟫ < 1`). -/
noncomputable def orthAtom (u v : E) : E :=
  (Real.sqrt (1 - ⟪u, v⟫ ^ 2))⁻¹ • (u - ⟪u, v⟫ • v)

lemma sqrt_facts {c : ℝ} (h0 : 0 ≤ c) (h1 : c < 1) :
    0 < Real.sqrt (1 - c ^ 2) ∧ Real.sqrt (1 - c ^ 2) ^ 2 = 1 - c ^ 2 := by
  have h : 0 < 1 - c ^ 2 := by nlinarith
  exact ⟨Real.sqrt_pos.mpr h, Real.sq_sqrt h.le⟩

lemma orthAtom_inner {u v : E} (hv : ‖v‖ = 1) : ⟪v, orthAtom u v⟫ = 0 := by
  simp [orthAtom, inner_smul_right, inner_sub_right, real_inner_comm, hv]

lemma orthAtom_norm {u v : E} (hu : ‖u‖ = 1) (hv : ‖v‖ = 1)
    (h0 : 0 ≤ ⟪u, v⟫) (h1 : ⟪u, v⟫ < 1) : ‖orthAtom u v‖ = 1 := by
  obtain ⟨hs, hs2⟩ := sqrt_facts h0 h1
  have key : ‖u - ⟪u, v⟫ • v‖ ^ 2 = 1 - ⟪u, v⟫ ^ 2 := by
    rw [norm_sub_sq_real, norm_smul, inner_smul_right, hu, hv]
    simp only [Real.norm_eq_abs, mul_one, sq_abs]; ring
  have : ‖u - ⟪u, v⟫ • v‖ = Real.sqrt (1 - ⟪u, v⟫ ^ 2) := by
    rw [← key, Real.sqrt_sq (norm_nonneg _)]
  rw [orthAtom, norm_smul, this, norm_inv, Real.norm_of_nonneg hs.le, inv_mul_cancel₀ hs.ne']

/-- **Non-identifiability, realised by an actual ReLU autoencoder.**
The dictionary `{v, orthAtom u v}` has two *orthogonal* unit atoms, yet the tied-weight
ReLU autoencoder built on it reconstructs every datum `a • u + b • v` exactly. -/
theorem relu_orthogonal_perfect {u v : E} (hu : ‖u‖ = 1) (hv : ‖v‖ = 1)
    (h0 : 0 ≤ ⟪u, v⟫) (h1 : ⟪u, v⟫ < 1) {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    max 0 ⟪v, a • u + b • v⟫ • v
      + max 0 ⟪orthAtom u v, a • u + b • v⟫ • orthAtom u v = a • u + b • v := by
  obtain ⟨hs, hs2⟩ := sqrt_facts h0 h1
  have hvv : ⟪v, v⟫ = 1 := by rw [real_inner_self_eq_norm_sq, hv]; norm_num
  have huu : ⟪u, u⟫ = 1 := by rw [real_inner_self_eq_norm_sq, hu]; norm_num
  have e1 : ⟪v, a • u + b • v⟫ = a * ⟪u, v⟫ + b := by
    rw [inner_add_right, inner_smul_right, inner_smul_right, hvv, real_inner_comm u v]; ring
  have e2 : ⟪orthAtom u v, a • u + b • v⟫ = a * Real.sqrt (1 - ⟪u, v⟫ ^ 2) := by
    have : ⟪u - ⟪u, v⟫ • v, a • u + b • v⟫ = a * (1 - ⟪u, v⟫ ^ 2) := by
      simp only [inner_sub_left, inner_add_right, inner_smul_right, inner_smul_left, hvv, huu,
        real_inner_comm u v, conj_trivial]
      ring
    rw [orthAtom, inner_smul_left, this, conj_trivial]
    nth_rewrite 2 [← hs2]
    field_simp
  rw [e1, e2, max_eq_right (by positivity), max_eq_right (by positivity), orthAtom, smul_smul,
    mul_assoc, mul_inv_cancel₀ hs.ne', mul_one, smul_sub, smul_smul, add_smul]
  abel

/-- **The bias has one direction.** If two unit atoms `d₁, d₂` reconstruct both true features
with nonnegative codes, their similarity is at most the true similarity:
the features can only look *further apart* than they are, never closer. -/
theorem reported_le_true {u v d₁ d₂ : E} (hu : ‖u‖ = 1) (hv : ‖v‖ = 1)
    (hd₁ : ‖d₁‖ = 1) (hd₂ : ‖d₂‖ = 1) (h0 : 0 ≤ ⟪u, v⟫)
    {a₁ b₁ a₂ b₂ : ℝ} (ha₁ : 0 ≤ a₁) (hb₁ : 0 ≤ b₁) (ha₂ : 0 ≤ a₂) (hb₂ : 0 ≤ b₂)
    (eu : u = a₁ • d₁ + b₁ • d₂) (ev : v = a₂ • d₁ + b₂ • d₂) :
    ⟪d₁, d₂⟫ ≤ ⟪u, v⟫ := by
  rcases le_or_gt ⟪d₁, d₂⟫ 0 with ht | ht
  · exact ht.trans h0
  have h11 : ⟪d₁, d₁⟫ = 1 := by rw [real_inner_self_eq_norm_sq, hd₁]; norm_num
  have h22 : ⟪d₂, d₂⟫ = 1 := by rw [real_inner_self_eq_norm_sq, hd₂]; norm_num
  have ht1 : ⟪d₁, d₂⟫ ≤ 1 := by simpa [hd₁, hd₂] using real_inner_le_norm d₁ d₂
  have exp : ∀ p q r s : ℝ, ⟪p • d₁ + q • d₂, r • d₁ + s • d₂⟫
      = p * r + q * s + ⟪d₁, d₂⟫ * (p * s + q * r) := by
    intro p q r s
    simp only [inner_add_left, inner_add_right, inner_smul_left, inner_smul_right, h11, h22,
      real_inner_comm d₁ d₂, conj_trivial]
    ring
  have one_le : ∀ p q : ℝ, 0 ≤ p → 0 ≤ q → ‖p • d₁ + q • d₂‖ = 1 → 1 ≤ p + q := by
    intro p q hp hq hn
    have := exp p q p q
    rw [real_inner_self_eq_norm_sq, hn] at this
    nlinarith [mul_nonneg hp hq, mul_nonneg (mul_nonneg hp hq) (sub_nonneg.mpr ht1)]
  have hU := one_le a₁ b₁ ha₁ hb₁ (eu ▸ hu)
  have hV := one_le a₂ b₂ ha₂ hb₂ (ev ▸ hv)
  have hp : ⟪u, v⟫ = a₁ * a₂ + b₁ * b₂ + ⟪d₁, d₂⟫ * (a₁ * b₂ + b₁ * a₂) := by
    rw [eu, ev, exp]
  have hprod : 1 ≤ (a₁ + b₁) * (a₂ + b₂) := by nlinarith
  rw [hp]
  nlinarith [mul_nonneg (add_nonneg (mul_nonneg ha₁ ha₂) (mul_nonneg hb₁ hb₂))
    (sub_nonneg.mpr ht1), mul_nonneg ht.le (sub_nonneg.mpr hprod)]

/-- **Price of merging, lower bound.** One shared unit atom `d` leaves total squared error
at least `1 - ⟪u,v⟫` on the two features. -/
theorem merge_error_ge {u v d : E} (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) (hd : ‖d‖ = 1)
    (h0 : 0 ≤ ⟪u, v⟫) (s t : ℝ) :
    1 - ⟪u, v⟫ ≤ ‖u - s • d‖ ^ 2 + ‖v - t • d‖ ^ 2 := by
  set c := ⟪u, v⟫ with hc
  set p := ⟪u, d⟫ with hp
  set q := ⟪v, d⟫ with hq
  have huu : ⟪u, u⟫ = 1 := by rw [real_inner_self_eq_norm_sq, hu]; norm_num
  have hvv : ⟪v, v⟫ = 1 := by rw [real_inner_self_eq_norm_sq, hv]; norm_num
  have hdd : ⟪d, d⟫ = 1 := by rw [real_inner_self_eq_norm_sq, hd]; norm_num
  have bessel : ∀ x y : ℝ, 0 ≤ 1 - 2 * (x * p + y * q) + x ^ 2 + y ^ 2 + 2 * x * y * c := by
    intro x y
    have h : 0 ≤ ⟪d - (x • u + y • v), d - (x • u + y • v)⟫ := real_inner_self_nonneg
    simp only [inner_sub_left, inner_sub_right, inner_add_left, inner_add_right, inner_smul_left,
      inner_smul_right, huu, hvv, hdd, conj_trivial, real_inner_comm u v, real_inner_comm u d,
      real_inner_comm v d, ← hc, ← hp, ← hq] at h
    linarith
  have hpq : p ^ 2 + q ^ 2 ≤ 1 + c := by
    have hb := bessel (p / (1 + c)) (q / (1 + c))
    have hc1 : 0 < 1 + c := by linarith
    have h2 : 0 ≤ (1 + c) ^ 2 * (1 - 2 * (p / (1 + c) * p + q / (1 + c) * q) + (p / (1 + c)) ^ 2
        + (q / (1 + c)) ^ 2 + 2 * (p / (1 + c)) * (q / (1 + c)) * c) := by positivity
    have h3 : (1 + c) ^ 2 * (1 - 2 * (p / (1 + c) * p + q / (1 + c) * q) + (p / (1 + c)) ^ 2
        + (q / (1 + c)) ^ 2 + 2 * (p / (1 + c)) * (q / (1 + c)) * c)
        = (1 + c) ^ 2 - 2 * (1 + c) * (p ^ 2 + q ^ 2) + p ^ 2 + q ^ 2 + 2 * p * q * c := by
      field_simp
    rw [h3] at h2
    nlinarith [mul_nonneg h0 (sq_nonneg (p - q))]
  have e1 : ‖u - s • d‖ ^ 2 = 1 - 2 * s * p + s ^ 2 := by
    rw [norm_sub_sq_real, norm_smul, inner_smul_right, hu, hd, ← hp]
    simp only [Real.norm_eq_abs, mul_one, sq_abs]; ring
  have e2 : ‖v - t • d‖ ^ 2 = 1 - 2 * t * q + t ^ 2 := by
    rw [norm_sub_sq_real, norm_smul, inner_smul_right, hv, hd, ← hq]
    simp only [Real.norm_eq_abs, mul_one, sq_abs]; ring
  rw [e1, e2]
  nlinarith [sq_nonneg (s - p), sq_nonneg (t - q)]

/-- **Price of merging, attained.** The halfway atom achieves that bound, so merging costs
exactly `1 - ⟪u,v⟫`, which vanishes as the features align. -/
theorem merge_error_attained {u v : E} (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) (h0 : 0 ≤ ⟪u, v⟫) :
    ∃ d : E, ‖d‖ = 1 ∧ ∃ s : ℝ, 0 ≤ s ∧
      ‖u - s • d‖ ^ 2 + ‖v - s • d‖ ^ 2 = 1 - ⟪u, v⟫ := by
  have hn : ‖u + v‖ ^ 2 = 2 + 2 * ⟪u, v⟫ := by rw [norm_add_sq_real, hu, hv]; ring
  have hpos : 0 < ‖u + v‖ := by
    rcases (norm_nonneg (u + v)).eq_or_lt with h | h
    · rw [← h] at hn; nlinarith
    · exact h
  refine ⟨‖u + v‖⁻¹ • (u + v), ?_, ‖u + v‖ / 2, by positivity, ?_⟩
  · rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hpos.ne']
  · have hs : (‖u + v‖ / 2) • (‖u + v‖⁻¹ • (u + v)) = (1 / 2 : ℝ) • (u + v) := by
      rw [smul_smul]; congr 1; field_simp
    rw [hs]
    have a1 : u - (1 / 2 : ℝ) • (u + v) = (1 / 2 : ℝ) • (u - v) := by module
    have a2 : v - (1 / 2 : ℝ) • (u + v) = (-(1 / 2) : ℝ) • (u - v) := by module
    rw [a1, a2, norm_smul, norm_smul, mul_pow, mul_pow, norm_sub_sq_real, hu, hv]
    norm_num; ring

/-- **Sparsity breaks the tie, against every rival pair.** Suppose unit atoms `d₁, d₂` rebuild both
true features with nonnegative codes. Then rebuilding `a • u + b • v` through them costs total
activation at least `a + b`, which is exactly what the true pair `u, v` costs. -/
theorem l1_true_le {u v d₁ d₂ : E} (hu : ‖u‖ = 1) (hv : ‖v‖ = 1)
    (hd₁ : ‖d₁‖ = 1) (hd₂ : ‖d₂‖ = 1)
    {a₁ b₁ a₂ b₂ : ℝ} (ha₁ : 0 ≤ a₁) (hb₁ : 0 ≤ b₁) (ha₂ : 0 ≤ a₂) (hb₂ : 0 ≤ b₂)
    (eu : u = a₁ • d₁ + b₁ • d₂) (ev : v = a₂ • d₁ + b₂ • d₂)
    {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    a • u + b • v = (a * a₁ + b * a₂) • d₁ + (a * b₁ + b * b₂) • d₂ ∧
      a + b ≤ (a * a₁ + b * a₂) + (a * b₁ + b * b₂) := by
  have key : ∀ p q : ℝ, 0 ≤ p → 0 ≤ q → ‖p • d₁ + q • d₂‖ = 1 → 1 ≤ p + q := by
    intro p q hp hq hn
    calc (1 : ℝ) = ‖p • d₁ + q • d₂‖ := hn.symm
      _ ≤ ‖p • d₁‖ + ‖q • d₂‖ := norm_add_le _ _
      _ = p + q := by rw [norm_smul, norm_smul, hd₁, hd₂, Real.norm_of_nonneg hp,
                          Real.norm_of_nonneg hq]; ring
  have hU := key a₁ b₁ ha₁ hb₁ (eu ▸ hu)
  have hV := key a₂ b₂ ha₂ hb₂ (ev ▸ hv)
  refine ⟨?_, by nlinarith [mul_nonneg ha (sub_nonneg.mpr hU), mul_nonneg hb (sub_nonneg.mpr hV)]⟩
  conv_lhs => rw [eu, ev]
  module

/-- **The tie is broken strictly.** If a true feature needs *both* atoms of a genuinely two-atom
rival pair, its activation cost is strictly more than `1`, the cost with the true atom. -/
theorem l1_strict {u d₁ d₂ : E} (hu : ‖u‖ = 1) (hd₁ : ‖d₁‖ = 1) (hd₂ : ‖d₂‖ = 1)
    (hne : d₁ ≠ d₂) {p q : ℝ} (hp : 0 < p) (hq : 0 < q) (eu : u = p • d₁ + q • d₂) :
    1 < p + q := by
  have hlt : ⟪d₁, d₂⟫ < 1 := inner_lt_one_iff_real_of_norm_eq_one hd₁ hd₂ |>.mpr hne
  have hsq : (1 : ℝ) = p ^ 2 + q ^ 2 + 2 * p * q * ⟪d₁, d₂⟫ := by
    have h : ‖u‖ ^ 2 = p ^ 2 + q ^ 2 + 2 * p * q * ⟪d₁, d₂⟫ := by
      rw [eu, norm_add_sq_real, norm_smul, norm_smul, inner_smul_left, inner_smul_right, hd₁, hd₂]
      simp only [Real.norm_eq_abs, mul_one, sq_abs, conj_trivial]; ring
    rw [hu] at h; linarith
  nlinarith [mul_pos (mul_pos hp hq) (sub_pos.mpr hlt)]

/-- **Where the sparsity fix stops working.** Given a spare atom, one *composite* atom for
"both on" costs `‖u + v‖ < 2`, cheaper than the two true atoms. So a sparsity penalty can still
prefer a wrong dictionary when features fire together and atoms are plentiful. -/
theorem composite_cheaper {u v : E} (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) (hne : u ≠ v) :
    ‖u + v‖ < 1 + 1 := by
  have hlt : ⟪u, v⟫ < 1 := inner_lt_one_iff_real_of_norm_eq_one hu hv |>.mpr hne
  have h : ‖u + v‖ ^ 2 = 2 + 2 * ⟪u, v⟫ := by rw [norm_add_sq_real, hu, hv]; ring
  nlinarith [norm_nonneg (u + v)]

/-- **Tightening the cone recovers the truth.** If a pair `d₁, d₂` rebuilds both true features with
nonnegative codes, and each `dᵢ` is itself a nonnegative mix of the true features (the cone is no
wider than the data), then the pair *is* the true pair, up to order. -/
theorem tight_cone_recovers {u v d₁ d₂ : E} (hu : ‖u‖ = 1) (hv : ‖v‖ = 1)
    (hd₁ : ‖d₁‖ = 1) (hd₂ : ‖d₂‖ = 1) (hli : LinearIndependent ℝ ![u, v])
    {a₁ b₁ a₂ b₂ p₁ q₁ p₂ q₂ : ℝ} (ha₁ : 0 ≤ a₁) (hb₁ : 0 ≤ b₁) (ha₂ : 0 ≤ a₂) (hb₂ : 0 ≤ b₂)
    (hp₁ : 0 ≤ p₁) (hq₁ : 0 ≤ q₁) (hp₂ : 0 ≤ p₂) (hq₂ : 0 ≤ q₂)
    (eu : u = a₁ • d₁ + b₁ • d₂) (ev : v = a₂ • d₁ + b₂ • d₂)
    (e₁ : d₁ = p₁ • u + q₁ • v) (e₂ : d₂ = p₂ • u + q₂ • v) :
    (d₁ = u ∧ d₂ = v) ∨ (d₁ = v ∧ d₂ = u) := by
  have ind := LinearIndependent.pair_iff.mp hli
  have one : ∀ {t : ℝ} {x y : E}, 0 ≤ t → ‖x‖ = 1 → ‖y‖ = 1 → x = t • y → x = y := by
    intro t x y ht hx hy h
    have : t = 1 := by
      have := congrArg norm h
      rw [hx, norm_smul, hy, Real.norm_of_nonneg ht] at this; linarith
    rw [h, this, one_smul]
  have hu' : (a₁ * p₁ + b₁ * p₂ - 1) • u + (a₁ * q₁ + b₁ * q₂) • v = 0 := by
    have : u = a₁ • (p₁ • u + q₁ • v) + b₁ • (p₂ • u + q₂ • v) := by rw [← e₁, ← e₂]; exact eu
    calc _ = (a₁ • (p₁ • u + q₁ • v) + b₁ • (p₂ • u + q₂ • v)) - u := by module
      _ = 0 := by rw [← this, sub_self]
  have hv' : (a₂ * p₁ + b₂ * p₂) • u + (a₂ * q₁ + b₂ * q₂ - 1) • v = 0 := by
    have : v = a₂ • (p₁ • u + q₁ • v) + b₂ • (p₂ • u + q₂ • v) := by rw [← e₁, ← e₂]; exact ev
    calc _ = (a₂ • (p₁ • u + q₁ • v) + b₂ • (p₂ • u + q₂ • v)) - v := by module
      _ = 0 := by rw [← this, sub_self]
  obtain ⟨h1, h2⟩ := ind _ _ hu'
  obtain ⟨h3, h4⟩ := ind _ _ hv'
  have z1 : a₁ * q₁ = 0 := by nlinarith [mul_nonneg ha₁ hq₁, mul_nonneg hb₁ hq₂]
  have z2 : b₁ * q₂ = 0 := by nlinarith [mul_nonneg ha₁ hq₁, mul_nonneg hb₁ hq₂]
  have z3 : a₂ * p₁ = 0 := by nlinarith [mul_nonneg ha₂ hp₁, mul_nonneg hb₂ hp₂]
  have z4 : b₂ * p₂ = 0 := by nlinarith [mul_nonneg ha₂ hp₁, mul_nonneg hb₂ hp₂]
  rcases mul_eq_zero.mp z1 with ha | hq
  · -- `u` uses only `d₂`
    right
    have hb : b₁ ≠ 0 := by rintro rfl; simp [ha] at h1
    have hq2 : q₂ = 0 := (mul_eq_zero.mp z2).resolve_left hb
    have hd2u : d₂ = u := one hp₂ hd₂ hu (by rw [e₂, hq2]; simp)
    have ha2 : a₂ ≠ 0 := by rintro rfl; simp [hq2] at h4
    have hp1 : p₁ = 0 := (mul_eq_zero.mp z3).resolve_left ha2
    exact ⟨one hq₁ hd₁ hv (by rw [e₁, hp1]; simp), hd2u⟩
  · left
    have hd1u : d₁ = u := one hp₁ hd₁ hu (by rw [e₁, hq]; simp)
    have hb2 : b₂ ≠ 0 := by rintro rfl; simp [hq] at h4
    have hp2 : p₂ = 0 := (mul_eq_zero.mp z4).resolve_left hb2
    exact ⟨hd1u, one hq₂ hd₂ hv (by rw [e₂, hp2]; simp)⟩

end ConeBias

#print axioms ConeBias.relu_orthogonal_perfect
#print axioms ConeBias.reported_le_true
#print axioms ConeBias.merge_error_ge
#print axioms ConeBias.merge_error_attained
#print axioms ConeBias.l1_true_le
#print axioms ConeBias.l1_strict
#print axioms ConeBias.composite_cheaper
#print axioms ConeBias.tight_cone_recovers
