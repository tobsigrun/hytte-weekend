"""
simulator_v2.py — Norse sivilisasjon-simulator.

Implementerer alle 5 faser per år basert på oppgavebeskrivelsen:
  Growth → Conflict → Trade → Winter → Environment

Parametre er ukjente og estimeres fra observasjoner via ABC.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

OCEAN=10; PLAINS=11; EMPTY=0; SETTLEMENT=1; PORT=2; RUIN=3; FOREST=4; MOUNTAIN=5
CODE_TO_CLASS = {OCEAN:0, PLAINS:0, EMPTY:0, SETTLEMENT:1, PORT:2, RUIN:3, FOREST:4, MOUNTAIN:5}
N_CLASSES = 6
N4 = [(-1,0),(1,0),(0,-1),(0,1)]
N8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

@dataclass
class Params:
    """Skjulte parametere — samme for alle seeds i en runde."""
    food_per_forest:         float = 3.0
    food_per_plains:         float = 1.0
    growth_threshold:        float = 8.0
    expand_pop_min:          int   = 15
    expand_radius:           int   = 3
    port_wealth_min:         float = 6.0
    longship_tech_min:       float = 5.0
    raid_range:              int   = 4
    longship_raid_bonus:     int   = 6
    desperate_food_level:    float = 3.0
    raid_prob_normal:        float = 0.15
    raid_prob_desperate:     float = 0.40
    raid_strength:           float = 0.30
    raid_loot_frac:          float = 0.20
    conquest_ratio:          float = 0.80
    trade_range:             int   = 6
    trade_food_bonus:        float = 2.0
    trade_wealth_bonus:      float = 2.0
    tech_diffusion:          float = 0.10
    winter_severity:         float = 2.0
    winter_variance:         float = 1.5
    collapse_food_threshold: float = -3.0
    reclaim_radius:          int   = 3
    reclaim_pop_min:         int   = 8
    forest_regrowth_prob:    float = 0.15
    plains_regrowth_prob:    float = 0.10
    n_years:                 int   = 50


@dataclass
class S:
    """En settlement."""
    x: int; y: int
    pop:      int   = 10
    food:     float = 5.0
    wealth:   float = 1.0
    defense:  float = 3.0
    tech:     float = 1.0
    port:     bool  = False
    longship: bool  = False
    faction:  int   = 0
    alive:    bool  = True
    damage:   float = 0.0


class Simulator:
    def __init__(self, init_grid, init_settlements, params: Params = None):
        """
        init_grid: list[list[int]]  — H×W terreng-koder
        init_settlements: list[dict] — {x, y, has_port, alive}
        """
        self.p  = params or Params()
        self.H  = len(init_grid)
        self.W  = len(init_grid[0])
        self.G0 = np.array(init_grid, dtype=np.int32)
        self.S0 = [
            S(x=s["x"], y=s["y"],
              pop=10, food=5.0, wealth=1.0, defense=3.0, tech=1.0,
              port=s.get("has_port", False), faction=i)
            for i, s in enumerate(init_settlements)
            if s.get("alive", True)
        ]

    # ── Hjelpere ──────────────────────────────────────────────────────
    def _adj(self, grid, x, y, typ):
        """Tell naboer av gitt type (N8)."""
        c = 0
        for dy,dx in N8:
            ny,nx = y+dy, x+dx
            if 0<=ny<self.H and 0<=nx<self.W and grid[ny,nx]==typ:
                c += 1
        return c

    def _coastal(self, grid, x, y):
        for dy,dx in N4:
            ny,nx = y+dy, x+dx
            if 0<=ny<self.H and 0<=nx<self.W and grid[ny,nx]==OCEAN:
                return True
        return False

    def _mdist(self, a, b):
        return abs(a.x-b.x) + abs(a.y-b.y)

    def _alive(self, setts):
        return [s for s in setts if s.alive]

    # ── Fase 1: Vekst ─────────────────────────────────────────────────
    def _growth(self, grid, setts, rng):
        p = self.p
        for s in self._alive(setts):
            # Mat fra nabo-terreng
            s.food += (self._adj(grid,s.x,s.y,FOREST) * p.food_per_forest +
                       self._adj(grid,s.x,s.y,PLAINS) * p.food_per_plains +
                       self._adj(grid,s.x,s.y,EMPTY)  * p.food_per_plains * 0.5)

            # Befolkningsvekst
            if s.food > p.growth_threshold:
                g = max(1, int(s.food / p.growth_threshold))
                s.pop += g; s.food -= g * 1.5

            # Teknologi og rikdom
            s.tech   += 0.05 + 0.01 * s.wealth
            s.wealth += s.pop * 0.05
            s.defense = max(s.defense, s.pop * 0.3)

            # Port-utvikling ved kyst
            if not s.port and self._coastal(grid, s.x, s.y):
                if s.wealth >= p.port_wealth_min and rng.random() < 0.3:
                    s.port = True
                    grid[s.y, s.x] = PORT

            # Langskip
            if s.port and not s.longship and s.tech >= p.longship_tech_min:
                if rng.random() < 0.2:
                    s.longship = True

            # Ekspansjon til nabo-plains
            if s.pop >= p.expand_pop_min and rng.random() < 0.15:
                r = p.expand_radius
                cands = []
                for dy in range(-r, r+1):
                    for dx in range(-r, r+1):
                        nx, ny = s.x+dx, s.y+dy
                        if not (1 <= nx < self.W-1 and 1 <= ny < self.H-1):
                            continue
                        if grid[ny,nx] not in (PLAINS, EMPTY):
                            continue
                        if all(abs(o.x-nx)+abs(o.y-ny) >= 2 for o in self._alive(setts)):
                            cands.append((nx, ny))
                if cands:
                    nx, ny = cands[rng.integers(len(cands))]
                    coastal = self._coastal(grid, nx, ny)
                    ns = S(x=nx, y=ny,
                           pop=max(3, s.pop//4), food=s.food*0.3,
                           wealth=s.wealth*0.2, defense=2.0,
                           tech=s.tech*0.8,
                           port=coastal and rng.random()<0.3,
                           faction=s.faction)
                    grid[ny,nx] = PORT if ns.port else SETTLEMENT
                    setts.append(ns)
                    s.pop  -= ns.pop
                    s.food -= ns.food
        return setts

    # ── Fase 2: Konflikt ──────────────────────────────────────────────
    def _conflict(self, grid, setts, rng):
        p = self.p
        alive = self._alive(setts)
        for att in alive:
            if not att.alive: continue
            desperate = att.food < p.desperate_food_level
            prob = p.raid_prob_desperate if desperate else p.raid_prob_normal
            if rng.random() > prob: continue

            max_r = p.raid_range + (p.longship_raid_bonus if att.longship else 0)
            targets = [t for t in alive
                       if t.alive and t is not att
                       and t.faction != att.faction
                       and self._mdist(att,t) <= max_r]
            if not targets: continue

            tgt = targets[rng.integers(len(targets))]
            atk = att.pop * p.raid_strength + att.defense*0.3 + att.tech*0.2
            dfn = tgt.defense + tgt.pop * 0.2

            if atk > dfn * (0.6 if desperate else 0.8):
                lf = tgt.food   * p.raid_loot_frac
                lw = tgt.wealth * p.raid_loot_frac
                att.food   += lf;  tgt.food   -= lf
                att.wealth += lw;  tgt.wealth -= lw
                tgt.damage += atk * 0.3
                tgt.defense = max(0, tgt.defense - atk*0.1)
                if tgt.damage > tgt.pop * p.conquest_ratio:
                    tgt.faction = att.faction
                    tgt.damage  = 0

        for s in alive: s.damage = 0
        return setts

    # ── Fase 3: Handel ────────────────────────────────────────────────
    def _trade(self, grid, setts, rng):
        p = self.p
        ports = [s for s in self._alive(setts) if s.port]
        for i, a in enumerate(ports):
            for b in ports[i+1:]:
                if self._mdist(a,b) > p.trade_range: continue
                if a.faction != b.faction and rng.random() < 0.3: continue
                a.food += p.trade_food_bonus;   b.food += p.trade_food_bonus
                a.wealth += p.trade_wealth_bonus; b.wealth += p.trade_wealth_bonus
                avg = (a.tech + b.tech) / 2
                a.tech += (avg - a.tech) * p.tech_diffusion
                b.tech += (avg - b.tech) * p.tech_diffusion
        return setts

    # ── Fase 4: Vinter ────────────────────────────────────────────────
    def _winter(self, grid, setts, rng):
        p = self.p
        sev = max(0, p.winter_severity + rng.normal(0, p.winter_variance))
        for s in self._alive(setts):
            s.food -= sev * (1 + s.pop * 0.1)
            if sev > 4: s.pop = max(0, s.pop - max(1, int(sev*0.3)))
            if s.food < p.collapse_food_threshold or s.pop <= 0:
                s.alive = False
                grid[s.y, s.x] = RUIN
                nearby = [o for o in self._alive(setts)
                          if o.faction == s.faction and self._mdist(s,o) <= 5]
                if nearby and s.pop > 0:
                    ref = max(1, s.pop // len(nearby))
                    for o in nearby: o.pop += ref
                s.pop = 0
        return setts

    # ── Fase 5: Miljø ─────────────────────────────────────────────────
    def _environment(self, grid, setts, rng):
        p = self.p
        alive = self._alive(setts)
        ruins = [(x,y) for y in range(self.H)
                 for x in range(self.W) if grid[y,x]==RUIN]

        for rx,ry in ruins:
            reclaimed = False
            for s in alive:
                if abs(s.x-rx)+abs(s.y-ry) <= p.reclaim_radius and s.pop >= p.reclaim_pop_min:
                    if rng.random() < 0.2:
                        coastal = self._coastal(grid, rx, ry)
                        ns = S(x=rx, y=ry,
                               pop=max(2, s.pop//5), food=s.food*0.2,
                               wealth=s.wealth*0.15, defense=1.5,
                               tech=s.tech*0.7,
                               port=coastal and rng.random()<0.4,
                               faction=s.faction)
                        grid[ry,rx] = PORT if ns.port else SETTLEMENT
                        setts.append(ns)
                        s.pop -= ns.pop
                        reclaimed = True
                        break
            if not reclaimed:
                if rng.random() < p.forest_regrowth_prob:
                    grid[ry,rx] = FOREST
                elif rng.random() < p.plains_regrowth_prob:
                    grid[ry,rx] = PLAINS
        return setts

    # ── Full simulering ───────────────────────────────────────────────
    def run(self, sim_seed=0):
        rng  = np.random.default_rng(sim_seed)
        grid = self.G0.copy()
        setts = [S(x=s.x, y=s.y, pop=s.pop, food=s.food, wealth=s.wealth,
                   defense=s.defense, tech=s.tech, port=s.port, faction=s.faction)
                 for s in self.S0]
        for _ in range(self.p.n_years):
            setts = self._growth(grid, setts, rng)
            setts = self._conflict(grid, setts, rng)
            setts = self._trade(grid, setts, rng)
            setts = self._winter(grid, setts, rng)
            setts = self._environment(grid, setts, rng)
        return grid, setts

    def prior(self, n_sims=50, base_seed=0):
        """Kjør n_sims og returner H×W×6 sannsynlighetsmatrise."""
        counts = np.zeros((self.H, self.W, N_CLASSES), dtype=np.float32)
        for i in range(n_sims):
            g, _ = self.run(base_seed + i)
            for y in range(self.H):
                for x in range(self.W):
                    counts[y, x, CODE_TO_CLASS.get(int(g[y,x]), 0)] += 1
        pred = (counts + 0.5) / (n_sims + 0.5 * N_CLASSES)
        pred = np.maximum(pred, 0.005)
        pred /= pred.sum(axis=-1, keepdims=True)
        return pred

    def summary_stats(self, n_sims=20, base_seed=0):
        """Beregn summary statistics for ABC-matching."""
        n_counts, pops, foods = [], [], []
        for i in range(n_sims):
            _, setts = self.run(base_seed + i)
            alive = [s for s in setts if s.alive]
            if alive:
                n_counts.append(len(alive))
                pops.extend([s.pop for s in alive])
                foods.extend([s.food for s in alive])
        if not n_counts:
            return {"n": 0, "pop": 0, "food": 0}
        return {
            "n":    float(np.mean(n_counts)),
            "pop":  float(np.mean(pops)),
            "food": float(np.mean(foods)),
        }