"""Skill-agnostic data models for FF14 mitigation & healing planning.

No job names or expansion-specific rules are hardcoded here: all abilities,
gear/substat formulas, resource pools, GCD/weave budgets, timelines, and
partner probabilities are pure data so the planner survives job reworks
and level-cap increases via YAML updates.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

DamageType = Literal["physical", "magical", "special"]
SkillTargetScope = Literal["party", "self", "single_ally", "mt", "st", "boss_debuff"]
EventTargetScope = Literal["party", "mt", "st", "both_tanks"]
RoleType = Literal["healer", "tank", "dps", "custom"]
ObjectivePreset = Literal["balanced", "dps_greedy", "safe", "solo_carry"]


class LevelStatConstants(BaseModel):
    """Level-cap formula constants (defaults: Lv.100; editable for future caps)."""

    level: int = 100
    base_substat: int = 420
    base_piety: int = 440
    level_div: int = 2780
    tenacity_mit_coeff: float = 112.0   # floor(coeff * (TEN - base_sub) / div) / 1000
    piety_mp_coeff: float = 150.0       # +floor(coeff * (PIE - base_pie) / div) MP per 3s tick
    base_combat_mp_per_tick: float = 200.0


class GearStats(BaseModel):
    """Player gear & substat parameters that affect mitigation, healing, and MP economy."""

    item_level: int | None = Field(
        default=None,
        ge=1,
        description="Optional average item level (e.g. 770 Week-1 -> 790 BiS) for automatic tier HP/heal scaling",
    )
    tenacity: int = Field(default=420, ge=0, description="Tank Tenacity (TEN) -> passive mitigation")
    piety: int = Field(default=440, ge=0, description="Healer Piety (PIE) -> combat MP regen per 3s tick")
    determination: int = Field(default=2000, ge=0, description="Determination (DET)")
    spell_or_skill_speed: int = Field(default=420, ge=0, description="SS/SKS (informational; gcd_s drives timing)")
    heal_scale_multiplier: float = Field(
        default=1.0,
        gt=0.0,
        description="Direct multiplier on kit heal/shield values (e.g. from higher ilvl / MND / DET)",
    )
    filler_gcd_mp_cost: float = Field(
        default=0.0,
        ge=0.0,
        description="Baseline MP spent per filler attack GCD (e.g. 400 MP for healers, 0 for tanks)",
    )
    lucid_dreaming_mp_per_sec: float = Field(
        default=0.0,
        ge=0.0,
        description="Average MP/s from regular MP-recovery CDs when Lucid is not modeled as an explicit skill",
    )
    raise_mp_cost: float = Field(default=2400.0, ge=0.0, description="MP cost of one Raise")
    planned_raise_reserve: int = Field(
        default=0,
        ge=0,
        description="Number of emergency Raises worth of MP to keep in reserve at all times",
    )
    constants: LevelStatConstants = Field(default_factory=LevelStatConstants)

    def tenacity_passive_mitigation(self, role: RoleType) -> float:
        """Compute passive damage reduction from Tenacity (applies to tanks)."""
        if role != "tank":
            return 0.0
        delta = max(0, self.tenacity - self.constants.base_substat)
        permille = math.floor(self.constants.tenacity_mit_coeff * delta / self.constants.level_div)
        return max(0.0, min(0.30, permille / 1000.0))

    def combat_mp_per_3s_tick(self) -> float:
        """Exact natural combat MP regained per 3.0s server tick from Piety."""
        delta = max(0, self.piety - self.constants.base_piety)
        bonus_per_tick = math.floor(self.constants.piety_mp_coeff * delta / self.constants.level_div)
        return self.constants.base_combat_mp_per_tick + bonus_per_tick

    def combat_mp_regen_per_sec(self) -> float:
        """Combat MP regen per second from Piety + optional averaged Lucid."""
        return (self.combat_mp_per_3s_tick() / 3.0) + self.lucid_dreaming_mp_per_sec

    def net_baseline_mp_per_sec(self, gcd_s: float) -> float:
        """Net MP/s before mitigation/heal skills = (PIE regen + Lucid) - (filler GCD drain)."""
        filler_drain = self.filler_gcd_mp_cost / gcd_s if gcd_s > 0 else 0.0
        return self.combat_mp_regen_per_sec() - filler_drain

    def mp_floor(self) -> float:
        """Minimum MP floor reserved for emergency raises."""
        return self.raise_mp_cost * self.planned_raise_reserve


class ResourcePool(BaseModel):
    """Generic named resource pool (MP, Addersgall, Aetherflow, Lily, Oath, etc.)."""

    name: str
    initial: float = 0.0
    maximum: float = 100.0
    regen_per_sec: float = 0.0
    gain_per_filler_gcd: float = Field(
        default=0.0,
        ge=0.0,
        description="Resource gained on attacking the boss (pauses automatically during downtime)",
    )
    gain_per_player_aa: float = Field(
        default=0.0,
        ge=0.0,
        description="Resource gained on each player auto-attack against a targetable boss (e.g. Paladin Oath +5/AA; pauses in downtime)",
    )
    dps_potency_per_unit: float = Field(
        default=0.0,
        ge=0.0,
        description="Expected DPS potency lost per 1 unit spent on healing/mitigation instead of damage (e.g. Aetherflow = 100p Energy Drain)",
    )
    min_reserve: float = Field(default=0.0, ge=0.0, description="Minimum balance to keep in reserve")


class SkillDef(BaseModel):
    """Generic representation of any defensive, barrier, healing, or MP recovery action."""

    id: str
    name: str
    action_id: int | None = None
    cooldown_s: float = Field(ge=0.0)
    max_charges: int = Field(default=1, ge=1)
    duration_s: float = Field(default=0.0, ge=0.0)
    cast_time_s: float = Field(default=0.0, ge=0.0)
    slidecast_window_s: float = Field(default=0.5, ge=0.0)
    animation_lock_s: float = Field(default=0.65, ge=0.0)
    is_gcd: bool = False
    weave_cost: int = Field(default=1, ge=0, le=2)
    target_scope: SkillTargetScope = "party"
    requires_targetable_boss: bool = Field(
        default=False,
        description="True for boss debuffs (Reprisal/Feint/Addle) or attacks unavailable during downtime",
    )

    # Defensive / recovery effects
    mitigation_all: float = Field(default=0.0, ge=0.0, le=1.0)
    mitigation_physical: float = Field(default=0.0, ge=0.0, le=1.0)
    mitigation_magical: float = Field(default=0.0, ge=0.0, le=1.0)
    stack_group: str | None = None
    shield_value: float = Field(default=0.0, ge=0.0)
    shield_max_hp_ratio: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Optional shield sized as a fraction of target Max HP (e.g. 0.25 for TBN; bypasses heal_scale)",
    )
    shield_duration_s: float | None = Field(
        default=None,
        ge=0.0,
        description="Override shield duration (defaults to max(duration_s, 30s) when shield_value > 0)",
    )
    shield_stack_group: str | None = Field(
        default=None,
        description="Shields sharing the same non-null group overwrite (e.g. 'gcd_barrier'); null stacks independently",
    )
    heal_instant: float = Field(default=0.0, ge=0.0)
    heal_full_hp: bool = Field(
        default=False,
        description="If True, restores target to 100% Max HP (e.g. White Mage Benediction)",
    )
    heal_hot_total: float = Field(default=0.0, ge=0.0)
    delayed_heal_value: float = Field(
        default=0.0,
        ge=0.0,
        description="Reactive/delayed heal that triggers when target HP falls below delayed_heal_trigger_ratio or on buff expiry (e.g. Excogitation, Shadowed Vigil)",
    )
    delayed_heal_trigger_ratio: float = Field(default=0.5, ge=0.0, le=1.0)
    # Job/patch/iLvl-agnostic in-game potency definitions (preferred over raw HP numbers!).
    # Materialized automatically from worst-case non-crit heal_per_100_potency (from clear logs or kit baseline).
    heal_potency: float = Field(default=0.0, ge=0.0, description="In-game instant heal potency (e.g. 400 for Indom/Rapture/Ixochole)")
    hot_potency_total: float = Field(default=0.0, ge=0.0, description="Total HoT potency across all ticks (e.g. 500 for 5x100p Soil/Kerachole)")
    shield_potency: float = Field(default=0.0, ge=0.0, description="In-game shield potency (e.g. 320 for Concitation/E.Prognosis II)")
    delayed_heal_potency: float = Field(default=0.0, ge=0.0, description="In-game delayed/reactive heal potency (e.g. 800 for Excogitation)")
    pet_potency_multiplier: float = Field(
        default=1.0,
        gt=0.0,
        le=1.5,
        description="Pet scaling factor relative to player potency (e.g. ~0.915 for Scholar Fairy/Seraph skills)",
    )
    guaranteed_crit_multiplier: float = Field(
        default=1.0,
        ge=1.0,
        le=2.0,
        description="Set >1.0 ONLY for guaranteed-crit skills (e.g. Recitation Deploy ~1.50); normal skills stay 1.0 (non-crit lower bound!)",
    )
    healing_received_bonus: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Target healing-received buff applied for duration_s (e.g. Asylum +0.10, Physis II +0.10, Protraction/Krasis +0.20; boosts spells & abilities)",
    )
    healing_magic_bonus: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Healing-magic potency buff applied for duration_s (e.g. Temperance/Neutral Sect/Philosophia +0.20 self, Fey Illumination +0.10 party)",
    )
    healing_magic_bonus_scope: Literal["self", "party"] = Field(
        default="self",
        description="Whether healing_magic_bonus applies only to the caster ('self') or to all healers in party ('party', e.g. Fey Illumination)",
    )
    is_healing_magic: bool | None = Field(
        default=None,
        description="True for healing spells affected by healing_magic_bonus; None defaults to is_gcd",
    )
    cleanses_debuff: bool = Field(
        default=False,
        description="True for cleanse skills (e.g. Esuna) that remove one cleansable debuff stack",
    )
    mp_regen_per_tick: float = Field(
        default=0.0,
        ge=0.0,
        description="MP restored per 3s server tick while buff is active (e.g. Lucid Dreaming = 550)",
    )

    # Generic resource interactions
    resource_costs: dict[str, float] = Field(default_factory=dict)
    resource_grants: dict[str, float] = Field(default_factory=dict)

    # Scheduling / ergonomic metadata
    lead_time_s: float = Field(default=1.5, ge=0.0)
    dps_cost: float = Field(default=0.05, ge=0.0)
    direct_potency_loss: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional explicit potency loss override (e.g. 0.0 for DPS-neutral Pneuma/Macrocosmos); None derives from GCD + resource potency",
    )
    notes: str = ""

    def effective_mitigation(self, damage_type: DamageType) -> float:
        """Return effective fractional damage reduction for a given damage type."""
        factors = [1.0 - self.mitigation_all]
        if damage_type == "physical":
            factors.append(1.0 - self.mitigation_physical)
        elif damage_type == "magical":
            factors.append(1.0 - self.mitigation_magical)
        remaining = 1.0
        for f in factors:
            remaining *= f
        return max(0.0, min(1.0, 1.0 - remaining))

    def needs_boss_target(self) -> bool:
        return self.requires_targetable_boss or self.target_scope == "boss_debuff"

    def effective_shield_duration(self) -> float:
        if self.shield_duration_s is not None:
            return self.shield_duration_s
        return self.duration_s if self.duration_s > 0 else 30.0

    def applies_to_event(self, event_scope: EventTargetScope, player_role: RoleType, player_is_mt: bool = True) -> bool:
        """Check whether this skill can mitigate/heal an event with the given target scope."""
        if self.target_scope in ("party", "boss_debuff"):
            return True
        if event_scope == "party":
            return False
        if self.target_scope == "single_ally":
            return True
        if self.target_scope == "self":
            if player_role != "tank":
                return False
            if event_scope == "both_tanks":
                return True
            return (event_scope == "mt" and player_is_mt) or (event_scope == "st" and not player_is_mt)
        if self.target_scope == event_scope:
            return True
        return False


class WeaveOverrideWindow(BaseModel):
    """Explicit weave availability window (e.g., extracted from own FFLogs or downtime)."""

    start_s: float
    end_s: float
    weave_slots_per_gcd: int = Field(ge=0, le=2)
    is_downtime: bool = False


class PrePullAction(BaseModel):
    """Action prepared during the countdown before pull (t < 0s, 0 DPS loss, MP resets to full)."""

    skill_id: str
    offset_s: float = Field(default=-3.0, le=0.0, description="Seconds before pull (e.g. -3.0s for Pre-pull Deploy)")
    target_channel: Literal["party", "mt", "st"] = "party"
    override_shield_value: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional override for combo prep (e.g. Recitation+Protraction+Adlo+Deploy crit shield)",
    )
    override_shield_potency: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional potency-based shield override (scales automatically with encounter non-crit heal_per_100_potency)",
    )
    consumes_cooldown: bool = True
    consumes_mp: bool = Field(
        default=False,
        description="If True, deducts the skill's MP cost at pull start (e.g. -2s Tank TBN that doesn't regen before t=0)",
    )


class GearSamplingRange(BaseModel):
    """Optional parameter ranges for gear/iLvl-conditioned RL training (Week-1 crafted -> BiS)."""

    gcd_min: float = Field(default=2.28, gt=1.0, le=3.5)
    gcd_max: float = Field(default=2.50, gt=1.0, le=3.5)
    piety_min: int = Field(default=440, ge=0)
    piety_max: int = Field(default=1800, ge=0)
    tenacity_min: int = Field(default=420, ge=0)
    tenacity_max: int = Field(default=2200, ge=0)
    heal_scale_min: float = Field(default=0.88, gt=0.1, le=3.0)
    heal_scale_max: float = Field(default=1.18, gt=0.1, le=3.0)
    hp_scale_min: float = Field(default=0.88, gt=0.1, le=3.0)
    hp_scale_max: float = Field(default=1.18, gt=0.1, le=3.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "GearSamplingRange":
        pairs = (
            ("gcd", self.gcd_min, self.gcd_max),
            ("piety", self.piety_min, self.piety_max),
            ("tenacity", self.tenacity_min, self.tenacity_max),
            ("heal_scale", self.heal_scale_min, self.heal_scale_max),
            ("hp_scale", self.hp_scale_min, self.hp_scale_max),
        )
        for name, lo, hi in pairs:
            if lo > hi:
                raise ValueError(f"{name}_min ({lo}) must be <= {name}_max ({hi})")
        return self


class PlayerKit(BaseModel):
    """User's editable skill kit, gear stats, and GCD/weave profile (completely job-agnostic)."""

    label: str
    role: RoleType = "healer"
    player_is_mt: bool = True
    reference_ilvl: int = Field(
        default=780,
        ge=1,
        description="Reference iLvl at which max_hp_party, max_hp_tank, and heal_scale_multiplier=1.0 are calibrated",
    )
    ilvl_hp_per_10: float = Field(
        default=0.075,
        ge=0.0,
        le=0.5,
        description="Fractional Max HP growth per +10 iLvl (e.g. 0.075 = +7.5% HP per +10 iLvl)",
    )
    ilvl_heal_per_10: float = Field(
        default=0.060,
        ge=0.0,
        le=0.5,
        description="Fractional heal/shield potency growth per +10 iLvl (e.g. 0.060 = +6.0% per +10 iLvl)",
    )
    gcd_s: float = Field(default=2.50, gt=1.0, le=3.5)
    base_weave_slots_per_gcd: int = Field(default=1, ge=0, le=2)
    burst_interval_s: float = Field(default=120.0, gt=0.0)
    burst_duration_s: float = Field(default=20.0, ge=0.0)
    burst_offset_s: float = Field(default=5.0, ge=0.0)
    burst_weave_slots_per_gcd: int = Field(default=0, ge=0, le=2)
    max_hp_party: float = Field(default=120_000.0, gt=0.0)
    max_hp_tank: float = Field(default=190_000.0, gt=0.0)
    tank_raidwide_damage_ratio: float = Field(
        default=1.0,
        gt=0.1,
        le=1.0,
        description="Tank armor + Tank Mastery ratio on party-wide hits (set ~0.62 for Lv.100 Savage kits)",
    )
    on_attack_heal_target: Literal["none", "mt", "st"] = Field(
        default="none",
        description="Optional passive heal on filler attack GCD (e.g. Kardia -> MT); pauses during downtime",
    )
    on_attack_heal_value: float = Field(default=0.0, ge=0.0)
    on_attack_heal_potency: float = Field(default=0.0, ge=0.0, description="In-game potency for on-attack passive heal (e.g. 170 for Kardia)")
    pet_auto_heal_per_3s_tick: float = Field(
        default=0.0,
        ge=0.0,
        description="Automatic pet/fairy single-target heal per 3s tick onto lowest-HP channel (e.g. Eos Embrace)",
    )
    pet_auto_heal_potency: float = Field(
        default=0.0,
        ge=0.0,
        description="In-game potency for pet 3s auto-heal (e.g. 180 for Eos Embrace; automatically applies 0.915 pet scaling)",
    )
    base_heal_per_100_potency: float = Field(
        default=8000.0,
        gt=0.0,
        description="Worst-case non-crit unbuffed heal HP per 100 potency (overridden automatically by timeline.observed_min_heal_per_100_potency when available)",
    )
    player_aa_interval_s: float = Field(
        default=2.24,
        gt=0.5,
        description="Player weapon auto-attack delay in seconds (used for player-AA gauges like Paladin Oath)",
    )
    filler_gcd_potency: float = Field(
        default=310.0,
        ge=0.0,
        description="Expected potency of one filler attack GCD (e.g. Broil IV = 310p)",
    )
    burst_dps_multiplier: float = Field(
        default=1.25,
        ge=1.0,
        le=2.0,
        description="Expected raid-buff DPS multiplier during 2-min burst windows",
    )
    gear_stats: GearStats = Field(default_factory=GearStats)
    resources: list[ResourcePool] = Field(default_factory=list)
    skills: list[SkillDef] = Field(default_factory=list)
    prepull_actions: list[PrePullAction] = Field(
        default_factory=list,
        description="Countdown prep actions cast before t=0 (e.g. -3s Pre-pull Deploy / Shield / Star)",
    )
    weave_overrides: list[WeaveOverrideWindow] = Field(default_factory=list)

    @model_validator(mode="after")
    def _materialize_potencies(self) -> "PlayerKit":
        """Convert potency-defined skills/passives/prepull shields using `base_heal_per_100_potency`."""
        unit = self.base_heal_per_100_potency / 100.0
        for sk in self.skills:
            mult = unit * sk.pet_potency_multiplier * sk.guaranteed_crit_multiplier
            if sk.heal_potency > 0.0:
                sk.heal_instant = round(sk.heal_potency * mult, 1)
            if sk.hot_potency_total > 0.0:
                sk.heal_hot_total = round(sk.hot_potency_total * mult, 1)
            if sk.shield_potency > 0.0:
                sk.shield_value = round(sk.shield_potency * mult, 1)
            if sk.delayed_heal_potency > 0.0:
                sk.delayed_heal_value = round(sk.delayed_heal_potency * mult, 1)
        if self.on_attack_heal_potency > 0.0:
            self.on_attack_heal_value = round(self.on_attack_heal_potency * unit, 1)
        if self.pet_auto_heal_potency > 0.0:
            self.pet_auto_heal_per_3s_tick = round(self.pet_auto_heal_potency * unit * 0.915, 1)
        for pp in self.prepull_actions:
            if pp.override_shield_potency is not None and pp.override_shield_potency > 0.0:
                pp.override_shield_value = round(pp.override_shield_potency * unit, 1)
        return self

    def is_in_burst(self, time_s: float) -> bool:
        """Return True if `time_s` falls inside a party raid-buff burst window."""
        if self.burst_duration_s <= 0.0 or time_s < self.burst_offset_s:
            return False
        return ((time_s - self.burst_offset_s) % self.burst_interval_s) < self.burst_duration_s

    def expected_skill_potency_loss(self, sk: SkillDef, time_s: float, is_free_downtime: bool = False) -> float:
        """Exact burst-weighted expected DPS potency lost by casting `sk` at `time_s`.

        - Downtime pre-shields that finish before boss return lose 0 GCD potency.
        - Resource opportunity cost (e.g. Aetherflow -> Energy Drain 100p) still counts if spent.
        - Casting inside a 2-min burst window multiplies potency loss by `burst_dps_multiplier`.
        """
        mult = self.burst_dps_multiplier if self.is_in_burst(time_s) else 1.0
        pool_map = {p.name: p for p in self.resources}
        res_loss = sum(
            rcost * pool_map[rname].dps_potency_per_unit
            for rname, rcost in sk.resource_costs.items()
            if rname in pool_map and pool_map[rname].dps_potency_per_unit > 0.0
        )
        gcd_loss = 0.0 if (is_free_downtime or not sk.is_gcd) else self.filler_gcd_potency
        base_loss = sk.direct_potency_loss if sk.direct_potency_loss is not None else (gcd_loss + res_loss)
        return round(base_loss * mult, 2)

    def weave_budget_at(self, time_s: float) -> int:
        """Return available oGCD weave slots per GCD around `time_s`."""
        for ov in self.weave_overrides:
            if ov.start_s <= time_s <= ov.end_s:
                return ov.weave_slots_per_gcd
        if self.burst_duration_s > 0 and time_s >= self.burst_offset_s:
            phase = (time_s - self.burst_offset_s) % self.burst_interval_s
            if phase < self.burst_duration_s:
                return self.burst_weave_slots_per_gcd
        return self.base_weave_slots_per_gcd

    def passive_self_mitigation_for(self, event_scope: EventTargetScope) -> float:
        """Passive mitigation from gear stats (e.g. Tank Tenacity on self-targeted hits)."""
        if self.role != "tank":
            return 0.0
        if event_scope == "both_tanks":
            return self.gear_stats.tenacity_passive_mitigation(self.role)
        if (event_scope == "mt" and self.player_is_mt) or (event_scope == "st" and not self.player_is_mt):
            return self.gear_stats.tenacity_passive_mitigation(self.role)
        return 0.0

    def resolved_resources(self) -> list[ResourcePool]:
        """Return resource pools with GearStats MP economy applied automatically to `mp`."""
        pools: list[ResourcePool] = []
        has_mp = False
        has_explicit_lucid = any(sk.mp_regen_per_tick > 0 for sk in self.skills)
        for pool in self.resources:
            if pool.name.lower() == "mp":
                has_mp = True
                if (
                    self.gear_stats.filler_gcd_mp_cost > 0
                    or self.gear_stats.lucid_dreaming_mp_per_sec > 0
                    or self.gear_stats.piety != 440
                ):
                    base_regen = self.gear_stats.net_baseline_mp_per_sec(self.gcd_s)
                else:
                    base_regen = pool.regen_per_sec
                mp_reserve = max(pool.min_reserve, self.gear_stats.mp_floor())
                pools.append(
                    ResourcePool(
                        name=pool.name,
                        initial=pool.initial,
                        maximum=pool.maximum,
                        regen_per_sec=base_regen,
                        gain_per_filler_gcd=pool.gain_per_filler_gcd,
                        min_reserve=mp_reserve,
                    )
                )
            else:
                pools.append(pool)
        if not has_mp and self.role == "healer" and (
            self.gear_stats.filler_gcd_mp_cost > 0 or self.gear_stats.planned_raise_reserve > 0
        ):
            pools.append(
                ResourcePool(
                    name="mp",
                    initial=10_000.0,
                    maximum=10_000.0,
                    regen_per_sec=self.gear_stats.net_baseline_mp_per_sec(self.gcd_s),
                    min_reserve=self.gear_stats.mp_floor(),
                )
            )
        return pools

    def with_gear_overrides(
        self,
        *,
        ilvl: int | None = None,
        timeline: "EncounterTimeline | None" = None,
        gcd_s: float | None = None,
        piety: int | None = None,
        tenacity: int | None = None,
        heal_scale: float | None = None,
        max_hp_party: float | None = None,
        max_hp_tank: float | None = None,
    ) -> "PlayerKit":
        """Return a deep copy with runtime gear / iLvl progression and encounter iLvl-sync applied cleanly.

        When `timeline` carries `ilvl_sync` (e.g. Ultimate sync caps) or FFLogs-observed `observed_max_hp_*`:
        - Any requested `ilvl` above `timeline.ilvl_sync` is automatically clamped to `timeline.ilvl_sync`.
        - When `observed_max_hp_party` / `observed_max_hp_tank` are present from real logs and no manual HP
          override is given, real observed Max HP is used as the authoritative baseline instead of hand estimates.
        """
        kit_copy = self.model_copy(deep=True)
        orig_heal_ref_ilvl = kit_copy.gear_stats.item_level if kit_copy.gear_stats.item_level is not None else kit_copy.reference_ilvl
        eff_ilvl = ilvl
        if timeline is not None and timeline.ilvl_sync is not None:
            base_ilvl = eff_ilvl if eff_ilvl is not None else orig_heal_ref_ilvl
            eff_ilvl = min(base_ilvl, timeline.ilvl_sync)

        # Anchor Max HP & worst-case non-crit heal_per_100_potency directly to real FFLogs clear observations
        # when available on the encounter timeline (completely independent of any hardcoded patch reference iLvl!)
        hp_ref_ilvl = orig_heal_ref_ilvl
        heal_ref_ilvl = orig_heal_ref_ilvl
        if timeline is not None and max_hp_party is None and timeline.observed_max_hp_party is not None:
            kit_copy.max_hp_party = float(timeline.observed_max_hp_party)
            if timeline.ilvl_sync is not None:
                hp_ref_ilvl = timeline.ilvl_sync
        if timeline is not None and max_hp_tank is None and timeline.observed_max_hp_tank is not None:
            kit_copy.max_hp_tank = float(timeline.observed_max_hp_tank)
            if timeline.ilvl_sync is not None:
                hp_ref_ilvl = timeline.ilvl_sync
        if timeline is not None and timeline.observed_min_heal_per_100_potency is not None:
            has_potency_skills = any(
                (s.heal_potency > 0 or s.hot_potency_total > 0 or s.shield_potency > 0 or s.delayed_heal_potency > 0)
                for s in kit_copy.skills
            )
            if has_potency_skills:
                kit_copy.base_heal_per_100_potency = float(timeline.observed_min_heal_per_100_potency)
                kit_copy.gear_stats.heal_scale_multiplier = 1.0
                kit_copy._materialize_potencies()
                if timeline.ilvl_sync is not None:
                    heal_ref_ilvl = timeline.ilvl_sync

        if eff_ilvl is not None:
            if eff_ilvl < 1 or eff_ilvl > 2000:
                raise ValueError(f"ilvl must be within [1, 2000], got {eff_ilvl}")
            hp_delta_tiers = max(-10.0, min(10.0, (float(eff_ilvl) - float(hp_ref_ilvl)) / 10.0))
            heal_delta_tiers = max(-10.0, min(10.0, (float(eff_ilvl) - float(heal_ref_ilvl)) / 10.0))
            hp_factor = max(0.4, (1.0 + kit_copy.ilvl_hp_per_10) ** hp_delta_tiers)
            heal_factor = max(0.4, (1.0 + kit_copy.ilvl_heal_per_10) ** heal_delta_tiers)
            kit_copy.gear_stats.item_level = eff_ilvl
            kit_copy.max_hp_party = round(kit_copy.max_hp_party * hp_factor, 0)
            kit_copy.max_hp_tank = round(kit_copy.max_hp_tank * hp_factor, 0)
            kit_copy.gear_stats.heal_scale_multiplier = round(
                kit_copy.gear_stats.heal_scale_multiplier * heal_factor, 3
            )
        if gcd_s is not None:
            kit_copy.gcd_s = gcd_s
        if piety is not None:
            kit_copy.gear_stats.piety = piety
        if tenacity is not None:
            kit_copy.gear_stats.tenacity = tenacity
        if heal_scale is not None:
            kit_copy.gear_stats.heal_scale_multiplier = heal_scale
        if max_hp_party is not None:
            kit_copy.max_hp_party = max_hp_party
        if max_hp_tank is not None:
            kit_copy.max_hp_tank = max_hp_tank
        return PlayerKit.model_validate(kit_copy.model_dump())

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PlayerKit":
        with open(path, "r", encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f))


class LiveFightState(BaseModel):
    """Mid-fight state snapshot for fast real-time replanning (e.g. after a Raise or slip)."""

    current_time_s: float = Field(ge=0.0)
    cooldowns_remaining: dict[str, float] = Field(default_factory=dict)
    active_buffs_remaining: dict[str, float] = Field(default_factory=dict)
    current_resources: dict[str, float] = Field(default_factory=dict)
    current_party_hp_ratio: float = Field(default=1.0, gt=0.0, le=1.0)
    current_mt_hp_ratio: float | None = Field(default=None, gt=0.0, le=1.0)
    current_st_hp_ratio: float | None = Field(default=None, gt=0.0, le=1.0)
    horizon_s: float | None = Field(default=None, gt=0.0)


class DamageEvent(BaseModel):
    """One incoming boss attack or mechanic checkpoint on the fight timeline."""

    id: str
    time_s: float = Field(ge=0.0, description="Damage application (impact) timestamp in seconds")
    snapshot_time_s: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional mitigation/shield snapshot time (defaults to time_s when omitted)",
    )
    name: str
    ability_id: int | None = None
    damage_type: DamageType = "magical"
    target_scope: EventTargetScope = "party"
    raw_damage: float = Field(default=0.0, ge=0.0, description="Total unmitigated damage across hit_count hits")
    mechanic_effect: Literal["normal", "set_hp_to_1", "hp_percent_damage"] = Field(
        default="normal",
        description="normal=mitigable damage, set_hp_to_1=forces HP to 1 bypassing mit/shields, hp_percent_damage=fraction of max HP",
    )
    hp_percent_fraction: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Used when mechanic_effect == 'hp_percent_damage' (e.g. 0.90 = 90% of max HP)",
    )
    doom_full_heal_duration_s: float | None = Field(
        default=None,
        gt=0.0,
        description="If set, target must reach 100% HP within this many seconds or die (Full-Heal Doom)",
    )
    esuna_required_count: int = Field(
        default=0,
        ge=0,
        description="Number of cleanse casts (Esuna) required on target before esuna_deadline_s",
    )
    esuna_deadline_s: float = Field(
        default=10.0,
        gt=0.0,
        description="Seconds until uncleansed debuff causes death",
    )
    hit_count: int = Field(default=1, ge=1)
    hit_interval_s: float = Field(
        default=0.0,
        ge=0.0,
        description="Spacing between hits for multi-hit attacks (0 = simultaneous / single hit)",
    )
    dot_total_damage: float = Field(default=0.0, ge=0.0)
    dot_duration_s: float = Field(default=15.0, gt=0.0)
    dot_tick_interval_s: float = Field(default=3.0, gt=0.0)
    dot_snapshot_mitigation: bool = Field(
        default=True,
        description="If True, mitigation at snapshot_time_s is locked for all subsequent DoT ticks",
    )
    requires_movement: bool = False
    min_survival_hp_ratio: float = Field(default=0.20, ge=0.0, le=0.95)
    recovery_target_ratio: float = Field(default=0.85, ge=0.0, le=1.0)

    def effective_snapshot_time(self) -> float:
        return self.snapshot_time_s if self.snapshot_time_s is not None else self.time_s


class MovementWindow(BaseModel):
    """Interval where casting (>0s cast time) is impractical or risky due to mechanics."""

    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    name: str = "Movement Mechanic"
    cast_interrupt_prob: float = Field(default=0.85, ge=0.0, le=1.0)


class DowntimeWindow(BaseModel):
    """Untargetable / phase-transition interval (Savage transitions & Ultimate phases)."""

    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    name: str = "Phase Transition"
    boss_targetable: bool = False
    party_can_act: bool = True
    clears_boss_debuffs: bool = True


class AutoAttackSegment(BaseModel):
    """Continuous boss auto-attack pressure on MT/ST (supports tank swaps)."""

    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    target: Literal["mt", "st", "both_tanks"] = "mt"
    damage_type: DamageType = "physical"
    raw_damage_per_hit: float = Field(gt=0.0)
    interval_s: float = Field(default=3.0, gt=0.5)


class PartnerActionProb(BaseModel):
    """Learned probability that co-healer / tank / party uses an action on an event."""

    event_id: str
    skill_name: str
    source_role: RoleType = "healer"
    target_channel: Literal["party", "mt", "st", "boss"] = "party"
    stack_group: str | None = None
    shield_stack_group: str | None = None
    duration_s: float = Field(default=15.0, ge=0.0)
    mitigation_all: float = Field(default=0.0, ge=0.0, le=1.0)
    mitigation_physical: float = Field(default=0.0, ge=0.0, le=1.0)
    mitigation_magical: float = Field(default=0.0, ge=0.0, le=1.0)
    shield_value: float = Field(default=0.0, ge=0.0)
    heal_value: float = Field(default=0.0, ge=0.0)
    probability: float = Field(ge=0.0, le=1.0)
    timing_mean_offset_s: float = -2.0
    timing_std_s: float = Field(default=1.0, ge=0.0)
    sample_count: int = Field(default=1, ge=1)
    non_tank_only: bool = Field(
        default=False,
        description="If True and target_channel=='party', applies ONLY to the non-tank 'party' channel without duplicating onto MT/ST",
    )

    def effective_mitigation(self, damage_type: DamageType) -> float:
        factors = [1.0 - self.mitigation_all]
        if damage_type == "physical":
            factors.append(1.0 - self.mitigation_physical)
        elif damage_type == "magical":
            factors.append(1.0 - self.mitigation_magical)
        remaining = 1.0
        for f in factors:
            remaining *= f
        return max(0.0, min(1.0, 1.0 - remaining))


class HpThresholdTrigger(BaseModel):
    """Generic mechanic where reaching an HP threshold triggers party/target damage.

    Models Ultimate/Savage full-heal-triggered blasts (e.g. healing a player/party to 100% HP
    immediately unleashes a mitigable raidwide burst). Supports both:
    - `must_trigger_before_end=False`: avoid accidentally topping off before mitigation is ready
      or right before another raidwide.
    - `must_trigger_before_end=True`: must be resolved (topped off) safely before `end_s` or wipe,
      forcing controlled mitigation + staggered recovery timing.
    """

    id: str
    name: str = "HP Full-Heal Trigger Blast"
    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    watch_channel: Literal["party", "mt", "st"] = "party"
    trigger_hp_ratio: float = Field(default=1.0, gt=0.0, le=1.0)
    blast_target_scope: EventTargetScope = "party"
    blast_raw_damage: float = Field(gt=0.0)
    blast_damage_type: DamageType = "magical"
    max_triggers: int = Field(default=1, ge=1)
    trigger_cooldown_s: float = Field(default=1.0, ge=0.0)
    must_trigger_before_end: bool = Field(
        default=False,
        description="If True, failing to trigger all `max_triggers` before `end_s` causes lethal expiry",
    )


class PartnerBaselineHealing(BaseModel):
    """Continuous baseline effective healing per 3s tick from co-healer & tank self-sustain (from FFLogs Healing)."""

    party_per_3s_tick: float = Field(default=0.0, ge=0.0)
    mt_per_3s_tick: float = Field(default=0.0, ge=0.0)
    st_per_3s_tick: float = Field(default=0.0, ge=0.0)


class EncounterTimeline(BaseModel):
    """Normalized fight timeline plus movement/downtime/AA segments and partner behavior."""

    encounter_name: str
    zone_name: str | None = None
    duration_s: float = Field(gt=0.0)
    ilvl_sync: int | None = Field(
        default=None,
        ge=1,
        le=2000,
        description="Optional encounter item-level sync cap (e.g. 790 for Dancing Mad Ultimate, 735 for FRU)",
    )
    observed_max_hp_party: float | None = Field(
        default=None,
        gt=0.0,
        description="Real lowest non-tank Max HP observed directly from FFLogs targetResources",
    )
    observed_max_hp_tank: float | None = Field(
        default=None,
        gt=0.0,
        description="Real lowest tank Max HP observed directly from FFLogs targetResources",
    )
    observed_min_heal_per_100_potency: float | None = Field(
        default=None,
        gt=0.0,
        description="Worst-case non-crit (hitType==1) 5th-percentile heal HP per 100 potency observed from clear logs (unbuffed lower bound!)",
    )
    events: list[DamageEvent]
    movement_windows: list[MovementWindow] = Field(default_factory=list)
    downtime_windows: list[DowntimeWindow] = Field(default_factory=list)
    auto_attacks: list[AutoAttackSegment] = Field(default_factory=list)
    hp_trigger_mechanics: list[HpThresholdTrigger] = Field(
        default_factory=list,
        description="Generic HP-threshold-triggered damage mechanics (e.g. full-heal triggers raidwide blast)",
    )
    partner_profile: list[PartnerActionProb] = Field(default_factory=list)
    partner_baseline_healing: PartnerBaselineHealing = Field(default_factory=PartnerBaselineHealing)

    def downtime_at(self, time_s: float) -> DowntimeWindow | None:
        for dw in self.downtime_windows:
            if dw.start_s <= time_s <= dw.end_s:
                return dw
        return None

    def is_boss_targetable(self, time_s: float) -> bool:
        dw = self.downtime_at(time_s)
        return True if dw is None else dw.boss_targetable

    def can_party_act(self, time_s: float) -> bool:
        dw = self.downtime_at(time_s)
        return True if dw is None else dw.party_can_act

    @classmethod
    def from_yaml(cls, path: str | Path) -> "EncounterTimeline":
        with open(path, "r", encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f))


class LogFilterConfig(BaseModel):
    """Curation rules to filter out Chad-healing, zombie clears, and speedkill outliers from FFLogs."""

    max_deaths: int = Field(default=0, ge=0)
    min_healer_effective_share: float = Field(default=0.35, ge=0.0, le=0.5)
    max_healer_effective_share: float = Field(default=0.65, ge=0.5, le=1.0)
    min_party_mit_casts_per_min: float = Field(default=1.0, ge=0.0)
    max_overheal_pct: float = Field(default=65.0, ge=0.0, le=100.0)
    duration_tolerance_ratio: float = Field(
        default=0.12,
        ge=0.0,
        le=0.5,
        description="Reject kills faster/slower than median kill duration by more than this ratio",
    )


class LogQualityReport(BaseModel):
    """Audit result for one FFLogs fight candidate."""

    report_code: str
    fight_id: int
    accepted: bool
    reasons: list[str] = Field(default_factory=list)
    duration_s: float
    deaths: int
    combined_healer_rdps: float = 0.0
    healer_effective_shares: dict[str, float] = Field(default_factory=dict)
    healer_overheal_pcts: dict[str, float] = Field(default_factory=dict)
    party_mit_casts_per_min: float = 0.0
    quality_score: float = 0.0


class PlannedAction(BaseModel):
    """A single scheduled action in the optimized plan."""

    event_id: str
    event_name: str
    event_time_s: float
    cast_at_s: float
    skill_id: str
    skill_name: str
    action_id: int | None = None
    target_scope: SkillTargetScope
    target_channel: Literal["party", "mt", "st", "boss"] = "party"
    is_gcd: bool
    weave_cost: int
    fallback_condition: str | None = None


class EventEvaluation(BaseModel):
    """Per-event survival & recovery summary under the optimized plan."""

    event_id: str
    time_s: float
    name: str
    target_scope: EventTargetScope
    raw_damage: float
    passive_gear_mitigation_pct: float = 0.0
    self_mitigation_pct: float
    partner_expected_mitigation_pct: float
    total_mitigation_pct: float
    effective_damage: float
    total_shield: float
    total_heal: float
    net_hp_after_hit: float
    max_hp: float
    survival_margin_pct: float
    used_skills: list[str]
    weave_used: int
    weave_budget: int
    resource_after: dict[str, float] = Field(default_factory=dict)


class ReplayEventSnapshot(BaseModel):
    """Ground-truth state recorded by the real-time combat engine at each event impact."""

    event_id: str
    time_s: float
    name: str
    target_scope: EventTargetScope
    hp_after: dict[str, float]
    shield_after: dict[str, float]
    mp_after: float
    died: bool


class ReplayVerification(BaseModel):
    """Exact chronological replay verification of a plan through the shared CombatEngine."""

    survived: bool
    first_death_time_s: float | None = None
    first_death_channel: str | None = None
    deficit_hp: float = 0.0
    min_hp_ratio: dict[str, float] = Field(default_factory=dict)
    filler_gcds: int = 0
    gcd_heals: int = 0
    downtime_free_gcds: int = 0
    overheal_pct: float = 0.0
    mp_min: float = 10_000.0
    expected_total_potency: float = 0.0
    expected_potency_lost: float = 0.0
    resource_potency_lost: float = 0.0
    dps_efficiency_pct: float = 100.0
    hp_triggers_fired: int = 0
    executed_actions: int = 0
    dropped_actions: int = 0
    event_snapshots: list[ReplayEventSnapshot] = Field(default_factory=list)


class OptimizationPlan(BaseModel):
    """Complete output of the mitigation & healing optimizer plus replay verification."""

    encounter_name: str
    kit_label: str
    preset: ObjectivePreset
    partner_trust: float
    status: str
    solve_time_ms: float = 0.0
    objective_value: float
    actions: list[PlannedAction]
    evaluations: list[EventEvaluation]
    replay: ReplayVerification | None = None
