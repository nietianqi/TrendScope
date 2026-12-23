"""配置：default.yaml 是唯一的默认值来源，这里只负责结构与校验。"""
from __future__ import annotations

from importlib.resources import files
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)  # 拼错的键直接报错


class Band(_Model):
    min: float
    name: str
    cap: tuple[float, float]
    style: str

    @model_validator(mode="after")
    def _bounds(self):
        if not 0 <= self.min < 100 or not 0 <= self.cap[0] <= self.cap[1] <= 1:
            raise ValueError("档位阈值或现货仓位上限无效")
        return self


class RegimeCfg(_Model):
    weights: dict[str, float]
    missing: Literal["conservative", "rescale"]
    min_coverage: float = Field(gt=0, le=1)
    vix_max: float
    vix_rise_5d_max: float
    usdjpy_vol_max: float
    us10y_change_max: float
    breadth_min: float
    sectors_min_ratio: float = Field(ge=0, le=1)
    bands: list[Band]

    @model_validator(mode="after")
    def _check(self):
        if any(w < 0 for w in self.weights.values()) or abs(sum(self.weights.values()) - 100) > 1e-9:
            raise ValueError(f"评分权重合计必须为 100，当前 {sum(self.weights.values())}")
        mins = [b.min for b in self.bands]
        if not mins or mins != sorted(set(mins), reverse=True) or mins[-1] != 0:
            raise ValueError("bands 必须按 min 从高到低排列，且最后一档 min=0")
        return self


class SectorCfg(_Model):
    rank_weights: dict[int, float]
    strong_pct: float
    weak_pct: float
    top_n: int


class TrendCfg(_Model):
    pivot_window: int
    flat_tolerance: float
    slope_days: int
    breakout_window: int
    breakout_volume: float
    start_max_age: int
    accel_ret20: float
    accel_ext_atr: float
    climax_volume: float
    climax_ret60: float
    base_drawdown: float


class ScreenCfg(_Model):
    min_turnover: float
    min_history: int
    stages: list[int]
    score_weights: dict[str, float]
    quiet_max_drawdown: float
    quiet_max_day: float
    atr_invalid: float = Field(gt=0)
    max_invalid_pct: float
    max_per_sector: int = Field(gt=0)
    theme_warn: float
    focus_size: int = Field(gt=0)


class EarlyCfg(_Model):
    max_day: float = Field(gt=0)
    max_5d: float = Field(gt=0)
    max_20d: float = Field(gt=0)
    max_60d: float = Field(gt=0)
    max_from_low: float = Field(gt=0)
    max_above_ma20: float = Field(gt=0)
    max_below_ma60: float = Field(ge=0, lt=1)
    near_high: float = Field(gt=0, lt=1)
    min_volume_ratio: float = Field(gt=0)
    cooldown: int = Field(gt=0)


class FundamentalCfg(_Model):
    availability: Literal["observed", "estimated"]
    lag_days: int = Field(ge=0)
    stale_days: int
    min_checks: int
    improve_min: float
    weak_max: float
    revision_min: float


class ValidateCfg(_Model):
    horizons: list[int] = Field(min_length=1)
    cost_bps: float = Field(ge=0, lt=10000)

    @model_validator(mode="after")
    def _positive(self):
        if min(self.horizons) < 1:
            raise ValueError("持有期必须大于零")
        return self


class RiskCfg(_Model):
    min_score: float = Field(ge=0, le=100)
    per_trade: float = Field(gt=0, le=1)
    max_total_risk: float = Field(gt=0, le=1)
    max_stock: float = Field(gt=0, le=1)
    max_sector: float = Field(gt=0, le=1)
    max_theme: float = Field(gt=0, le=1)
    max_positions: int = Field(gt=0)
    max_drawdown: float = Field(gt=0, le=1)
    max_day_loss: float = Field(gt=0, le=1)
    lot: int = Field(gt=0)


class Config(_Model):
    early: EarlyCfg
    risk: RiskCfg
    regime: RegimeCfg
    sector: SectorCfg
    trend: TrendCfg
    screen: ScreenCfg
    fundamental: FundamentalCfg
    validate_: ValidateCfg = Field(alias="validate")

    def override(self, patch: dict) -> "Config":
        return Config.model_validate(_merge(self.model_dump(by_alias=True), patch))


def _merge(base: dict, patch: dict) -> dict:
    out = dict(base)
    for k, v in patch.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path | None = None) -> Config:
    base = yaml.safe_load(files("trendscope").joinpath("default.yaml").read_text(encoding="utf-8"))
    if path:
        base = _merge(base, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    return Config.model_validate(base)
