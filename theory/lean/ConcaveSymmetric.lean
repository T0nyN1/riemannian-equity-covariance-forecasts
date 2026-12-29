/-
Deterministic core of Proposition 6 in theory/propositions.md: a concave function that is
invariant under permutations of its arguments is largest, for a given sum, at equal arguments.
The probabilistic part (concavity and symmetry of w ↦ E log det (∑ wᵢ zᵢ zᵢᵀ)) is not formalized.
-/
import Mathlib.Analysis.Convex.Jensen
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Basic.Real.Basic
import Mathlib.Data.ZMod.Defs
import Mathlib.Tactic

open Finset

theorem concave_symm_le_mean {m : ℕ} [NeZero m] {s : Set (Fin m → ℝ)} {f : (Fin m → ℝ) → ℝ}
    (hf : ConcaveOn ℝ s f)
    (hsym : ∀ σ : Equiv.Perm (Fin m), ∀ w ∈ s, w ∘ σ ∈ s ∧ f (w ∘ σ) = f w)
    {w : Fin m → ℝ} (hw : w ∈ s) :
    f w ≤ f (fun _ => (∑ i, w i) / m) := by
  have hm : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne m)
  have key := hf.le_map_sum (t := (univ : Finset (Fin m))) (w := fun _ => (1 / m : ℝ))
    (p := fun k => w ∘ (Equiv.addRight k))
    (fun _ _ => by positivity) (by simp [hm]) (fun k _ => (hsym _ w hw).1)
  have h1 : ∑ k : Fin m, (1 / m : ℝ) • f (w ∘ (Equiv.addRight k)) = f w := by
    simp only [(hsym _ w hw).2, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, smul_eq_mul]
    field_simp
  have h2 : ∑ k : Fin m, (1 / m : ℝ) • (w ∘ (Equiv.addRight k)) = fun _ => (∑ i, w i) / m := by
    funext j
    simp only [Finset.sum_apply, Pi.smul_apply, Function.comp, Equiv.coe_addRight, smul_eq_mul, ← mul_sum]
    rw [show ∑ k, w (j + k) = ∑ i, w i from Equiv.sum_comp (Equiv.addLeft j) w]
    ring
  rw [h1, h2] at key
  exact key

#print axioms concave_symm_le_mean
