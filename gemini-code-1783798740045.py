from __future__ import annotations

import asyncio
import time
import uuid
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np


class InternalAuctionState(str, Enum):
    ROTATIONAL = "ROTATIONAL"
    EXPLORING = "EXPLORING"
    VALUE_MIGRATION = "VALUE_MIGRATION"
    LEVERAGE_FLUSH = "LEVERAGE_FLUSH"
    INVALID = "INVALID"


class PositionState(str, Enum):
    PLANNED = "PLANNED"
    PENDING_ENTRY = "PENDING_ENTRY"
    OPEN = "OPEN"
    PENDING_EXIT = "PENDING_EXIT"
    CLOSED = "CLOSED"


class OrderStatus(str, Enum):
    PENDING_SUBMIT = "PENDING_SUBMIT"
    SUBMITTED = "SUBMITTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"


class PlaybookDecision(str, Enum):
    APPROVED = "APPROVED"
    DEFERRED = "DEFERRED"
    REJECTED = "REJECTED"


class PlaybookId(str, Enum):
    OPENING_ROTATION = "PB_OPENING_ROTATION"
    SWEEP_FADE = "PB_SWEEP_FADE"
    VALUE_MIGRATION = "PB_VALUE_MIGRATION"
    DOUBLE_DISTRIBUTION_REJECTION = "PB_DOUBLE_DISTRIBUTION_REJECTION"
    LVN_RECLAIM = "PB_LVN_RECLAIM"


@dataclass(frozen=True)
class StructuralConfig:
    tick_size: float = 0.25
    window_seconds: int = 30
    value_area_pct: float = 0.70
    min_profile_points: int = 3
    balanced_range_max_pct: float = 0.008
    opening_proximity_pct: float = 0.0025
    opening_range_ticks: int = 8


@dataclass(frozen=True)
class ExecutionConfig:
    account_equity: float = 100_000.0
    min_risk_pct: float = 0.0025
    max_risk_pct: float = 0.0060
    min_reward_r_multiple: float = 1.2
    max_daily_loss_pct: float = 0.02
    max_concurrent_positions: int = 1
    broker_latency_ticks: int = 1
    partial_fill_ratio: float = 0.5


@dataclass(frozen=True)
class TickData:
    timestamp: float
    session_id: str
    price: float
    volume: float


@dataclass(frozen=True)
class Candle:
    timestamp: str
    session_id: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    sub_footprint_deltas: Tuple[Tuple[float, float], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class AuctionObjective:
    target_price: float
    invalidation_price: float
    objective_type: str


@dataclass(frozen=True)
class RigorousAuctionContext:
    timestamp: float
    current_price: float
    session_id: str
    poc: Optional[float]
    vah: Optional[float]
    val: Optional[float]
    rolling_volatility: float
    dwell_ratio: float
    outside_volume_ratio: float
    normalized_v_poc: float
    normalized_v_width: float
    vsi: float


@dataclass
class MarketSnapshot:
    tick_index: int
    tick: TickData
    context: RigorousAuctionContext
    auction_state: InternalAuctionState
    current_bar: Candle


@dataclass(frozen=True)
class PlaybookEvidence:
    auction_state: InternalAuctionState
    current_price: float
    poc: Optional[float]
    vah: Optional[float]
    val: Optional[float]
    dwell_ratio: float
    outside_volume_ratio: float
    vsi: float
    normalized_v_poc: float
    normalized_v_width: float
    profile_points: int
    opening_reference: Optional[float] = None
    opening_range_high: Optional[float] = None
    opening_range_low: Optional[float] = None


@dataclass(frozen=True)
class ObserverAssessment:
    evidence: PlaybookEvidence
    objective: Optional[AuctionObjective]
    is_eligible_for_trading: bool
    reasoning: str


@dataclass(frozen=True)
class TradeThesis:
    thesis_id: str
    playbook_id: str
    auction_state: InternalAuctionState
    structural_entry: float
    structural_objective: float
    structural_invalidation: float
    session_id: str
    created_tick: int
    bias: str
    notes: str = ""


@dataclass
class Position:
    position_id: str
    thesis: TradeThesis
    state: PositionState = PositionState.PLANNED
    quantity: float = 0.0
    exit_price: Optional[float] = None
    close_reason: Optional[str] = None

    def transition_to(self, new_state: PositionState):
        allowed = {
            PositionState.PLANNED: {PositionState.PENDING_ENTRY, PositionState.CLOSED},
            PositionState.PENDING_ENTRY: {PositionState.OPEN, PositionState.CLOSED},
            PositionState.OPEN: {PositionState.PENDING_EXIT, PositionState.CLOSED},
            PositionState.PENDING_EXIT: {PositionState.CLOSED},
            PositionState.CLOSED: set(),
        }
        if new_state not in allowed[self.state]:
            raise RuntimeError(f"Illegal position transition {self.state} -> {new_state}")
        self.state = new_state


@dataclass
class AsyncOrder:
    order_id: str
    client_order_id: str
    position_id: str
    side: OrderSide
    order_type: OrderType
    price: float
    quantity: float
    filled_quantity: float = 0.0
    avg_fill_price: float = 0.0
    status: OrderStatus = OrderStatus.PENDING_SUBMIT
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def update_status(self, new_status: OrderStatus, filled: float = 0.0, price: float = 0.0):
        self.status = new_status
        self.filled_quantity = filled
        self.avg_fill_price = price
        self.updated_at = time.time()


@dataclass(frozen=True)
class JournalEvent:
    tick_index: int
    event_type: str
    reason: str
    source_component: str
    related_position: Optional[str] = None
    related_session: Optional[str] = None


class EventJournal:
    def __init__(self):
        self.events: List[JournalEvent] = []

    def log(self, tick_index: int, event_type: str, reason: str, source_component: str,
            related_position: Optional[str] = None, related_session: Optional[str] = None):
        self.events.append(JournalEvent(tick_index, event_type, reason, source_component, related_position, related_session))


class BadTickFilter:
    def __init__(self, window_size: int = 50, max_deviations: float = 4.0):
        self.max_deviations = max_deviations
        self.price_history = deque(maxlen=window_size)

    def is_valid(self, price: float) -> bool:
        if len(self.price_history) < 10:
            self.price_history.append(price)
            return True
        median = np.median(self.price_history)
        mad = np.median([abs(x - median) for x in self.price_history])
        threshold = max(mad * self.max_deviations, 0.0001 * price)
        if abs(price - median) > threshold:
            return False
        self.price_history.append(price)
        return True


class AuctionProfileEngine:
    def __init__(self, cfg: StructuralConfig):
        self.cfg = cfg
        self.current_session_id: Optional[str] = None
        self.session_volume_profile: Dict[float, float] = {}
        self.session_total_volume: float = 0.0
        self.tick_buffer: Deque[Tuple[float, float, float]] = deque()
        self.recent_prices: Deque[float] = deque(maxlen=200)
        self.poc: Optional[float] = None
        self.vah: Optional[float] = None
        self.val: Optional[float] = None
        self.prev_poc: Optional[float] = None
        self.prev_width: Optional[float] = None
        self.last_update_time: Optional[float] = None
        self.opening_reference: Optional[float] = None
        self.opening_range_high: Optional[float] = None
        self.opening_range_low: Optional[float] = None
        self.opening_ticks_seen: int = 0

    def snap(self, price: float) -> float:
        return round(round(price / self.cfg.tick_size) * self.cfg.tick_size, 5)

    def process_tick(self, tick: TickData) -> RigorousAuctionContext:
        now = tick.timestamp
        price = self.snap(tick.price)
        self.recent_prices.append(price)

        if self.current_session_id != tick.session_id:
            self.current_session_id = tick.session_id
            self.session_volume_profile.clear()
            self.session_total_volume = 0.0
            self.poc = self.vah = self.val = None
            self.prev_poc = self.prev_width = None
            self.tick_buffer.clear()
            self.last_update_time = None
            self.opening_reference = price
            self.opening_range_high = price
            self.opening_range_low = price
            self.opening_ticks_seen = 0

        self.session_volume_profile[price] = self.session_volume_profile.get(price, 0.0) + tick.volume
        self.session_total_volume += tick.volume
        self.tick_buffer.append((now, price, tick.volume))
        while self.tick_buffer and (now - self.tick_buffer[0][0]) > self.cfg.window_seconds:
            self.tick_buffer.popleft()

        self.opening_ticks_seen += 1
        if self.opening_range_high is None or price > self.opening_range_high:
            self.opening_range_high = price
        if self.opening_range_low is None or price < self.opening_range_low:
            self.opening_range_low = price

        self._compute_value_area()
        return self._generate_context(now, price)

    def _compute_value_area(self):
        if len(self.session_volume_profile) < self.cfg.min_profile_points:
            return
        self.poc = max(self.session_volume_profile, key=self.session_volume_profile.get)
        target_vol = self.session_total_volume * self.cfg.value_area_pct
        current_va = self.session_volume_profile[self.poc]
        sorted_prices = sorted(self.session_volume_profile.keys())
        poc_idx = sorted_prices.index(self.poc)
        low_idx = high_idx = poc_idx

        while current_va < target_vol:
            p_low = sorted_prices[low_idx - 1] if low_idx > 0 else None
            p_high = sorted_prices[high_idx + 1] if high_idx < len(sorted_prices) - 1 else None
            if p_low is None and p_high is None:
                break
            v_low = self.session_volume_profile.get(p_low, 0.0) if p_low is not None else 0.0
            v_high = self.session_volume_profile.get(p_high, 0.0) if p_high is not None else 0.0
            if v_low >= v_high:
                low_idx -= 1
                current_va += v_low
            else:
                high_idx += 1
                current_va += v_high
        self.val = sorted_prices[low_idx]
        self.vah = sorted_prices[high_idx]

    def _generate_context(self, now: float, price: float) -> RigorousAuctionContext:
        total_ticks = len(self.tick_buffer)
        rolling_vol = float(np.std(self.recent_prices)) if len(self.recent_prices) > 10 else self.cfg.tick_size
        rolling_vol = max(rolling_vol, self.cfg.tick_size)

        if total_ticks < 2 or self.last_update_time is None:
            self.last_update_time = now
            return RigorousAuctionContext(now, price, self.current_session_id, self.poc, self.vah, self.val,
                                          rolling_vol, 0.0, 0.0, 0.0, 0.0, 0.0)

        dt = max(now - self.last_update_time, 1e-6)
        self.last_update_time = now

        ticks_outside = 0
        volume_outside = 0.0
        total_window_volume = 0.0
        for _, p, v in self.tick_buffer:
            total_window_volume += v
            if self.vah is not None and self.val is not None and (p > self.vah or p < self.val):
                ticks_outside += 1
                volume_outside += v

        poc_delta = (self.poc - self.prev_poc) if (self.poc is not None and self.prev_poc is not None) else 0.0
        width = (self.vah - self.val) if (self.vah is not None and self.val is not None) else 0.0
        width_delta = (width - self.prev_width) if (width and self.prev_width is not None) else 0.0

        norm_v_poc = float(np.tanh((poc_delta / dt) / rolling_vol))
        norm_v_width = float(np.tanh((width_delta / dt) / rolling_vol))

        self.prev_poc = self.poc
        self.prev_width = width

        if self.session_total_volume > 0:
            vols = np.array(list(self.session_volume_profile.values()))
            probs = vols / self.session_total_volume
            entropy = -np.sum(probs * np.log2(probs + 1e-9))
            max_entropy = np.log2(len(self.session_volume_profile)) if len(self.session_volume_profile) > 1 else 1.0
            cohesion = 1.0 - (entropy / max_entropy)
        else:
            cohesion = 0.5

        vsi = (0.40 * abs(norm_v_poc)) + (0.35 * abs(norm_v_width)) + (0.25 * (1.0 - cohesion))
        return RigorousAuctionContext(
            timestamp=now,
            current_price=price,
            session_id=self.current_session_id,
            poc=self.poc,
            vah=self.vah,
            val=self.val,
            rolling_volatility=rolling_vol,
            dwell_ratio=ticks_outside / max(total_ticks, 1),
            outside_volume_ratio=(volume_outside / total_window_volume) if total_window_volume > 0 else 0.0,
            normalized_v_poc=norm_v_poc,
            normalized_v_width=norm_v_width,
            vsi=float(np.clip(vsi, 0.0, 1.0)),
        )


class AuctionStateEngine:
    def __init__(self, min_duration_seconds: float = 5.0):
        self.current_state = InternalAuctionState.ROTATIONAL
        self.min_duration = min_duration_seconds
        self.last_transition_time: Optional[float] = None

    def evaluate_state(self, ctx: RigorousAuctionContext) -> InternalAuctionState:
        now = ctx.timestamp
        if self.last_transition_time is None:
            self.last_transition_time = now
            return self.current_state

        t_in_state = now - self.last_transition_time
        if self.current_state == InternalAuctionState.ROTATIONAL:
            if abs(ctx.normalized_v_poc) > 0.85 and ctx.outside_volume_ratio > 0.40:
                self._transition_to(InternalAuctionState.LEVERAGE_FLUSH, now)
            elif ctx.dwell_ratio >= 0.40 and ctx.outside_volume_ratio >= 0.25 and t_in_state >= self.min_duration:
                self._transition_to(InternalAuctionState.EXPLORING, now)
        elif self.current_state == InternalAuctionState.EXPLORING:
            if ctx.dwell_ratio == 0.0:
                self._transition_to(InternalAuctionState.ROTATIONAL, now)
            elif ctx.dwell_ratio >= 0.75 and ctx.outside_volume_ratio >= 0.50 and t_in_state >= self.min_duration:
                self._transition_to(InternalAuctionState.VALUE_MIGRATION, now)
        elif self.current_state == InternalAuctionState.VALUE_MIGRATION:
            if ctx.vsi < 0.35 and abs(ctx.normalized_v_poc) < 0.15 and t_in_state >= self.min_duration:
                self._transition_to(InternalAuctionState.ROTATIONAL, now)
        elif self.current_state == InternalAuctionState.LEVERAGE_FLUSH:
            if abs(ctx.normalized_v_poc) < 0.30 and t_in_state >= self.min_duration:
                self._transition_to(InternalAuctionState.ROTATIONAL, now)
        return self.current_state

    def _transition_to(self, next_state: InternalAuctionState, ts: float):
        self.current_state = next_state
        self.last_transition_time = ts


class AsyncBrokerGateway(ABC):
    @abstractmethod
    async def get_live_equity(self) -> float: ...

    @abstractmethod
    async def submit_order(self, position_id: str, side: OrderSide, order_type: OrderType, price: float, quantity: float) -> AsyncOrder: ...

    @abstractmethod
    async def cancel_order(self, order_id: str) -> bool: ...

    @abstractmethod
    async def poll_order_updates(self) -> List[Tuple[str, OrderStatus, float, float]]: ...


class LiveMockBroker(AsyncBrokerGateway):
    def __init__(self, cash: float = 100000.0, ack_delay_ticks: int = 1, partial_fill_ratio: float = 0.5):
        self.cash = cash
        self.ack_delay_ticks = ack_delay_ticks
        self.partial_fill_ratio = partial_fill_ratio
        self.pending_queue: Deque[Tuple[int, str, OrderStatus, float, float]] = deque()
        self.tick_counter = 0

    async def get_live_equity(self) -> float:
        return self.cash

    async def submit_order(self, position_id: str, side: OrderSide, order_type: OrderType, price: float, quantity: float) -> AsyncOrder:
        oid = f"ord_{uuid.uuid4().hex[:8]}"
        order = AsyncOrder(order_id=oid, client_order_id=f"c_{oid}", position_id=position_id,
                           side=side, order_type=order_type, price=price, quantity=quantity,
                           status=OrderStatus.SUBMITTED)
        if quantity > 0:
            self.pending_queue.append((self.tick_counter + self.ack_delay_ticks, oid, OrderStatus.PARTIALLY_FILLED, quantity * self.partial_fill_ratio, price))
            self.pending_queue.append((self.tick_counter + self.ack_delay_ticks + 1, oid, OrderStatus.FILLED, quantity, price))
        return order

    async def cancel_order(self, order_id: str) -> bool:
        self.pending_queue = deque([x for x in self.pending_queue if x[1] != order_id])
        return True

    async def poll_order_updates(self) -> List[Tuple[str, OrderStatus, float, float]]:
        self.tick_counter += 1
        out = []
        keep = deque()
        while self.pending_queue:
            due_tick, oid, status, filled, price = self.pending_queue.popleft()
            if due_tick <= self.tick_counter:
                out.append((oid, status, filled, price))
            else:
                keep.append((due_tick, oid, status, filled, price))
        self.pending_queue = keep
        return out


class RiskManager:
    def __init__(self, exec_cfg: ExecutionConfig):
        self.exec_cfg = exec_cfg
        self.day_start_equity = exec_cfg.account_equity
        self.realized_pnl = 0.0

    def update_pnl(self, delta: float):
        self.realized_pnl += delta

    def daily_loss_breached(self) -> bool:
        return self.realized_pnl <= -(self.day_start_equity * self.exec_cfg.max_daily_loss_pct)

    def approve_thesis(self, thesis: TradeThesis) -> Tuple[bool, str]:
        dist = abs(thesis.structural_entry - thesis.structural_invalidation)
        if dist <= 0:
            return False, "Invalid stop distance"
        reward = abs(thesis.structural_objective - thesis.structural_entry)
        r_multiple = reward / dist
        if r_multiple < self.exec_cfg.min_reward_r_multiple:
            return False, "Insufficient reward-to-risk"
        risk_pct = dist / max(thesis.structural_entry, 1e-9)
        if not (self.exec_cfg.min_risk_pct <= risk_pct <= self.exec_cfg.max_risk_pct):
            return False, "Risk percentage outside limits"
        if self.daily_loss_breached():
            return False, "Daily loss limit breached"
        return True, "Approved"


class Playbook(ABC):
    playbook_id: PlaybookId

    @abstractmethod
    def evaluate(self, assessment: ObserverAssessment) -> Tuple[PlaybookDecision, str, Optional[TradeThesis]]: ...


class OpeningRotationPlaybook(Playbook):
    playbook_id = PlaybookId.OPENING_ROTATION

    def evaluate(self, assessment: ObserverAssessment) -> Tuple[PlaybookDecision, str, Optional[TradeThesis]]:
        e = assessment.evidence
        if e.auction_state != InternalAuctionState.ROTATIONAL:
            return PlaybookDecision.DEFERRED, "Not rotational", None
        if e.profile_points < 3:
            return PlaybookDecision.DEFERRED, "Insufficient profile data", None
        if e.opening_reference is None or e.opening_range_high is None or e.opening_range_low is None:
            return PlaybookDecision.DEFERRED, "Missing opening structure", None
        if e.vah is None or e.val is None:
            return PlaybookDecision.DEFERRED, "Missing value boundaries", None

        opening_range = max(e.opening_range_high - e.opening_range_low, 1e-9)
        if opening_range / max(e.opening_reference, 1e-9) > 0.01:
            return PlaybookDecision.DEFERRED, "Opening range still developing", None

        midpoint = (e.vah + e.val) / 2.0
        if abs(e.current_price - midpoint) / max(e.current_price, 1e-9) > 0.01:
            return PlaybookDecision.REJECTED, "Price not near opening auction balance", None
        if e.poc is None:
            return PlaybookDecision.DEFERRED, "POC unavailable", None

        bias = "SHORT" if e.current_price > midpoint else "LONG"
        objective = e.poc
        invalidation = e.opening_range_high if bias == "SHORT" else e.opening_range_low

        if bias == "SHORT" and objective >= e.current_price:
            return PlaybookDecision.REJECTED, "Short thesis geometry invalid", None
        if bias == "LONG" and objective <= e.current_price:
            return PlaybookDecision.REJECTED, "Long thesis geometry invalid", None

        thesis = TradeThesis(
            thesis_id=f"th_{uuid.uuid4().hex[:8]}",
            playbook_id=self.playbook_id.value,
            auction_state=e.auction_state,
            structural_entry=e.current_price,
            structural_objective=objective,
            structural_invalidation=invalidation,
            session_id=assessment.evidence.session_id if hasattr(assessment.evidence, "session_id") else "",
            created_tick=0,
            bias=bias,
            notes=assessment.reasoning,
        )
        return PlaybookDecision.APPROVED, "Opening rotation conditions met", thesis


class SweepFadePlaybook(Playbook):
    playbook_id = PlaybookId.SWEEP_FADE

    def evaluate(self, assessment: ObserverAssessment) -> Tuple[PlaybookDecision, str, Optional[TradeThesis]]:
        e = assessment.evidence
        if e.auction_state not in {InternalAuctionState.EXPLORING, InternalAuctionState.LEVERAGE_FLUSH}:
            return PlaybookDecision.DEFERRED, "State mismatch", None
        if e.vah is None or e.val is None:
            return PlaybookDecision.DEFERRED, "Missing value area", None
        above = e.current_price > e.vah
        below = e.current_price < e.val
        if not above and not below:
            return PlaybookDecision.DEFERRED, "No sweep outside value", None
        if e.vsi < 0.35:
            return PlaybookDecision.DEFERRED, "Insufficient rejection evidence", None

        bias = "SHORT" if above else "LONG"
        objective = e.poc if e.poc is not None else (e.val if above else e.vah)
        invalidation = e.current_price + 2.0 if bias == "SHORT" else e.current_price - 2.0

        if bias == "SHORT" and objective >= e.current_price:
            return PlaybookDecision.REJECTED, "Short geometry invalid", None
        if bias == "LONG" and objective <= e.current_price:
            return PlaybookDecision.REJECTED, "Long geometry invalid", None

        thesis = TradeThesis(
            thesis_id=f"th_{uuid.uuid4().hex[:8]}",
            playbook_id=self.playbook_id.value,
            auction_state=e.auction_state,
            structural_entry=e.current_price,
            structural_objective=objective,
            structural_invalidation=invalidation,
            session_id=assessment.evidence.session_id if hasattr(assessment.evidence, "session_id") else "",
            created_tick=0,
            bias=bias,
            notes=assessment.reasoning,
        )
        return PlaybookDecision.APPROVED, "Sweep fade conditions met", thesis


class ValueMigrationPlaybook(Playbook):
    playbook_id = PlaybookId.VALUE_MIGRATION

    def evaluate(self, assessment: ObserverAssessment) -> Tuple[PlaybookDecision, str, Optional[TradeThesis]]:
        e = assessment.evidence
        if e.auction_state != InternalAuctionState.VALUE_MIGRATION:
            return PlaybookDecision.DEFERRED, "Not in migration", None
        if e.vsi < 0.55:
            return PlaybookDecision.DEFERRED, "Migration not mature", None
        if e.poc is None:
            return PlaybookDecision.DEFERRED, "POC unavailable", None

        bias = "LONG" if e.normalized_v_poc >= 0 else "SHORT"
        objective = e.poc
        invalidation = e.val if bias == "LONG" else e.vah

        if bias == "SHORT" and objective >= e.current_price:
            return PlaybookDecision.REJECTED, "Short geometry invalid", None
        if bias == "LONG" and objective <= e.current_price:
            return PlaybookDecision.REJECTED, "Long geometry invalid", None

        thesis = TradeThesis(
            thesis_id=f"th_{uuid.uuid4().hex[:8]}",
            playbook_id=self.playbook_id.value,
            auction_state=e.auction_state,
            structural_entry=e.current_price,
            structural_objective=objective,
            structural_invalidation=invalidation,
            session_id=assessment.evidence.session_id if hasattr(assessment.evidence, "session_id") else "",
            created_tick=0,
            bias=bias,
            notes=assessment.reasoning,
        )
        return PlaybookDecision.APPROVED, "Value migration conditions met", thesis


class DoubleDistributionRejectionPlaybook(Playbook):
    playbook_id = PlaybookId.DOUBLE_DISTRIBUTION_REJECTION

    def evaluate(self, assessment: ObserverAssessment) -> Tuple[PlaybookDecision, str, Optional[TradeThesis]]:
        e = assessment.evidence
        if e.vah is None or e.val is None or e.poc is None:
            return PlaybookDecision.DEFERRED, "No structure", None
        if e.profile_points < 5:
            return PlaybookDecision.DEFERRED, "Need more profile data", None
        if e.auction_state not in {InternalAuctionState.EXPLORING, InternalAuctionState.ROTATIONAL}:
            return PlaybookDecision.DEFERRED, "State mismatch", None
        if e.vsi < 0.40:
            return PlaybookDecision.DEFERRED, "Insufficient structure evidence", None

        if e.current_price > e.vah:
            bias = "SHORT"
        elif e.current_price < e.val:
            bias = "LONG"
        else:
            return PlaybookDecision.DEFERRED, "Price not at distribution edge", None

        objective = e.poc
        invalidation = e.current_price + 2.5 if bias == "SHORT" else e.current_price - 2.5

        if bias == "SHORT" and objective >= e.current_price:
            return PlaybookDecision.REJECTED, "Short geometry invalid", None
        if bias == "LONG" and objective <= e.current_price:
            return PlaybookDecision.REJECTED, "Long geometry invalid", None

        thesis = TradeThesis(
            thesis_id=f"th_{uuid.uuid4().hex[:8]}",
            playbook_id=self.playbook_id.value,
            auction_state=e.auction_state,
            structural_entry=e.current_price,
            structural_objective=objective,
            structural_invalidation=invalidation,
            session_id=assessment.evidence.session_id if hasattr(assessment.evidence, "session_id") else "",
            created_tick=0,
            bias=bias,
            notes=assessment.reasoning,
        )
        return PlaybookDecision.APPROVED, "Double distribution rejection conditions met", thesis


class LVNReclaimPlaybook(Playbook):
    playbook_id = PlaybookId.LVN_RECLAIM

    def evaluate(self, assessment: ObserverAssessment) -> Tuple[PlaybookDecision, str, Optional[TradeThesis]]:
        e = assessment.evidence
        if e.auction_state not in {InternalAuctionState.EXPLORING, InternalAuctionState.VALUE_MIGRATION}:
            return PlaybookDecision.DEFERRED, "State mismatch", None
        if e.vsi < 0.45:
            return PlaybookDecision.DEFERRED, "No reclaim confirmation", None
        if e.poc is None:
            return PlaybookDecision.DEFERRED, "POC unavailable", None

        bias = "LONG" if e.normalized_v_width >= 0 else "SHORT"
        objective = e.poc
        invalidation = e.val if bias == "LONG" else e.vah

        if bias == "SHORT" and objective >= e.current_price:
            return PlaybookDecision.REJECTED, "Short geometry invalid", None
        if bias == "LONG" and objective <= e.current_price:
            return PlaybookDecision.REJECTED, "Long geometry invalid", None

        thesis = TradeThesis(
            thesis_id=f"th_{uuid.uuid4().hex[:8]}",
            playbook_id=self.playbook_id.value,
            auction_state=e.auction_state,
            structural_entry=e.current_price,
            structural_objective=objective,
            structural_invalidation=invalidation,
            session_id=assessment.evidence.session_id if hasattr(assessment.evidence, "session_id") else "",
            created_tick=0,
            bias=bias,
            notes=assessment.reasoning,
        )
        return PlaybookDecision.APPROVED, "LVN reclaim conditions met", thesis


class PlaybookEngine:
    def __init__(self, playbooks: Optional[List[Playbook]] = None):
        self.playbooks = playbooks or [
            OpeningRotationPlaybook(),
            SweepFadePlaybook(),
            ValueMigrationPlaybook(),
            DoubleDistributionRejectionPlaybook(),
            LVNReclaimPlaybook(),
        ]

    def evaluate(self, assessment: ObserverAssessment) -> Tuple[PlaybookDecision, str, Optional[TradeThesis]]:
        deferred_reason = None
        for pb in self.playbooks:
            decision, reason, thesis = pb.evaluate(assessment)
            if decision == PlaybookDecision.APPROVED:
                return decision, reason, thesis
            if decision == PlaybookDecision.DEFERRED and deferred_reason is None:
                deferred_reason = reason
        if deferred_reason is not None:
            return PlaybookDecision.DEFERRED, deferred_reason, None
        return PlaybookDecision.REJECTED, "No playbook matched", None


class Observer:
    def observe(self, state: InternalAuctionState, ctx: RigorousAuctionContext) -> ObserverAssessment:
        profile_points = 0
        if ctx.poc is not None:
            profile_points += 1
        if ctx.vah is not None:
            profile_points += 1
        if ctx.val is not None:
            profile_points += 1

        evidence = PlaybookEvidence(
            auction_state=state,
            current_price=ctx.current_price,
            poc=ctx.poc,
            vah=ctx.vah,
            val=ctx.val,
            dwell_ratio=ctx.dwell_ratio,
            outside_volume_ratio=ctx.outside_volume_ratio,
            vsi=ctx.vsi,
            normalized_v_poc=ctx.normalized_v_poc,
            normalized_v_width=ctx.normalized_v_width,
            profile_points=profile_points,
            opening_reference=None,
            opening_range_high=None,
            opening_range_low=None,
        )

        objective = None
        if state in {InternalAuctionState.EXPLORING, InternalAuctionState.LEVERAGE_FLUSH} and ctx.vah is not None and ctx.val is not None and ctx.poc is not None:
            if ctx.current_price > ctx.vah:
                objective = AuctionObjective(target_price=ctx.poc, invalidation_price=ctx.current_price + 2.0, objective_type="sweep_high")
            elif ctx.current_price < ctx.val:
                objective = AuctionObjective(target_price=ctx.poc, invalidation_price=ctx.current_price - 2.0, objective_type="sweep_low")

        return ObserverAssessment(evidence, objective, objective is not None, "Auction context observed")


class PositionManager:
    def __init__(self, broker: AsyncBrokerGateway, journal: EventJournal, exec_cfg: ExecutionConfig):
        self.broker = broker
        self.journal = journal
        self.exec_cfg = exec_cfg
        self.active_positions: Dict[str, Position] = {}
        self.tracked_orders: Dict[str, AsyncOrder] = {}
        self.risk = RiskManager(exec_cfg)

    def has_active_position(self) -> bool:
        return any(p.state in (PositionState.PLANNED, PositionState.PENDING_ENTRY, PositionState.OPEN, PositionState.PENDING_EXIT) for p in self.active_positions.values())

    async def run_tick(self, snapshot: MarketSnapshot, playbook_engine: PlaybookEngine, observer: Observer):
        """
        Main continuous orchestration step for managing life cycle of positions 
        and synchronization with the broker tracking.
        """
        idx = snapshot.tick_index
        price = snapshot.tick.price
        
        # 1. Poll broker order fills and map to Position State Transitions
        broker_updates = await self.broker.poll_order_updates()
        for ord_id, status, filled, fill_price in broker_updates:
            if ord_id in self.tracked_orders:
                order = self.tracked_orders[ord_id]
                order.update_status(status, filled, fill_price)
                pos = self.active_positions.get(order.position_id)
                
                if pos:
                    if status == OrderStatus.FILLED:
                        if pos.state == PositionState.PENDING_ENTRY:
                            pos.transition_to(PositionState.OPEN)
                            pos.quantity = filled
                            self.journal.log(idx, "POSITION_OPEN", f"Entry order filled at {fill_price}", "PositionManager", pos.position_id, snapshot.tick.session_id)
                        elif pos.state == PositionState.PENDING_EXIT:
                            pos.transition_to(PositionState.CLOSED)
                            pos.exit_price = fill_price
                            pos.close_reason = "Target/Invalidation Fill"
                            pnl = (fill_price - pos.thesis.structural_entry) * pos.quantity if pos.thesis.bias == "LONG" else (pos.thesis.structural_entry - fill_price) * pos.quantity
                            self.risk.update_pnl(pnl)
                            self.journal.log(idx, "POSITION_CLOSED", f"Exit order filled at {fill_price}. PnL: {pnl:.2f}", "PositionManager", pos.position_id, snapshot.tick.session_id)
                    
                    elif status == OrderStatus.REJECTED:
                        pos.transition_to(PositionState.CLOSED)
                        pos.close_reason = "Order Rejected by Broker Gateway"
                        self.journal.log(idx, "POSITION_REJECTED", "Broker rejected order execution path.", "PositionManager", pos.position_id, snapshot.tick.session_id)

        # 2. Manage Open Risk & Unconditional State Monitoring (Stops / Targets)
        for pos_id, pos in list(self.active_positions.items()):
            if pos.state == PositionState.OPEN:
                is_invalidated = (pos.thesis.bias == "LONG" and price <= pos.thesis.structural_invalidation) or (pos.thesis.bias == "SHORT" and price >= pos.thesis.structural_invalidation)
                is_targeted = (pos.thesis.bias == "LONG" and price >= pos.thesis.structural_objective) or (pos.thesis.bias == "SHORT" and price <= pos.thesis.structural_objective)
                
                if is_invalidated or is_targeted:
                    pos.transition_to(PositionState.PENDING_EXIT)
                    exit_side = OrderSide.SELL if pos.thesis.bias == "LONG" else OrderSide.BUY
                    reason_str = "Stop Loss Hit" if is_invalidated else "Profit Target Attained"
                    
                    exit_order = await self.broker.submit_order(
                        position_id=pos.position_id,
                        side=exit_side,
                        order_type=OrderType.MARKET,
                        price=price,
                        quantity=pos.quantity
                    )
                    self.tracked_orders[exit_order.order_id] = exit_order
                    self.journal.log(idx, "EXIT_SUBMITTED", f"Submitting exit due to {reason_str}", "PositionManager", pos.position_id, snapshot.tick.session_id)

            if pos.state == PositionState.CLOSED:
                del self.active_positions[pos_id]

        # 3. Check General Operational Risk Allocation Limits
        if self.has_active_position() or len(self.active_positions) >= self.exec_cfg.max_concurrent_positions:
            return

        # 4. Generate Strategy Thesis Evaluation & Playbook Matching via Observer Lens
        assessment = observer.observe(snapshot.auction_state, snapshot.context)

        decision, reason, thesis = playbook_engine.evaluate(assessment)
        if decision == PlaybookDecision.APPROVED and thesis is not None:
            # 5. Risk Assessment Gate Validation 
            approved, risk_reason = self.risk.approve_thesis(thesis)
            if approved:
                new_position = Position(position_id=f"pos_{uuid.uuid4().hex[:8]}", thesis=thesis)
                new_position.transition_to(PositionState.PENDING_ENTRY)
                
                risk_dist = abs(thesis.structural_entry - thesis.structural_invalidation)
                risk_amount = self.exec_cfg.account_equity * self.exec_cfg.max_risk_pct
                allocated_qty = max(1.0, round(risk_amount / (risk_dist if risk_dist > 0 else 1.0)))
                
                entry_side = OrderSide.BUY if thesis.bias == "LONG" else OrderSide.SELL
                entry_order = await self.broker.submit_order(
                    position_id=new_position.position_id,
                    side=entry_side,
                    order_type=OrderType.LIMIT,
                    price=thesis.structural_entry,
                    quantity=float(allocated_qty)
                )
                
                self.tracked_orders[entry_order.order_id] = entry_order
                self.active_positions[new_position.position_id] = new_position
                self.journal.log(idx, "ENTRY_SUBMITTED", f"Playbook {thesis.playbook_id} matching success: {reason}", "PositionManager", new_position.position_id, snapshot.tick.session_id)
            else:
                self.journal.log(idx, "THESIS_RISK_REJECTED", f"Risk block: {risk_reason}", "PositionManager", None, snapshot.tick.session_id)


class AuctionEngine:
    """
    Monolithic Engine Harness tying together the Auction Profile Engine,
    State transitions, Journal systems and Market orchestration loop.
    """
    def __init__(self, struct_cfg: StructuralConfig = StructuralConfig(), exec_cfg: ExecutionConfig = ExecutionConfig()):
        self.journal = EventJournal()
        self.filter = BadTickFilter()
        self.profile_engine = AuctionProfileEngine(struct_cfg)
        self.state_engine = AuctionStateEngine()
        self.broker = LiveMockBroker(cash=exec_cfg.account_equity, ack_delay_ticks=exec_cfg.broker_latency_ticks, partial_fill_ratio=exec_cfg.partial_fill_ratio)
        self.position_manager = PositionManager(self.broker, self.journal, exec_cfg)
        self.playbook_engine = PlaybookEngine()
        self.observer = Observer()
        self.tick_index = 0

    async def ingest_tick(self, raw_tick: TickData):
        if not self.filter.is_valid(raw_tick.price):
            self.journal.log(self.tick_index, "BAD_TICK_FILTERED", f"Filtered anomalous price: {raw_tick.price}", "AuctionEngine", None, raw_tick.session_id)
            return

        self.tick_index += 1
        
        context = self.profile_engine.process_tick(raw_tick)
        auction_state = self.state_engine.evaluate_state(context)
        
        mock_candle = Candle(
            timestamp=str(raw_tick.timestamp),
            session_id=raw_tick.session_id,
            open=raw_tick.price, high=raw_tick.price, low=raw_tick.price, close=raw_tick.price, volume=raw_tick.volume
        )
        
        snapshot = MarketSnapshot(
            tick_index=self.tick_index,
            tick=raw_tick,
            context=context,
            auction_state=auction_state,
            current_bar=mock_candle
        )
        
        await self.position_manager.run_tick(snapshot, self.playbook_engine, self.observer)


# ============================================================================
# Verification Demonstration Routine Block
# ============================================================================
async def main():
    print("Initializing AuctionOS v2 Execution Framework Lifecycle...")
    engine = AuctionEngine()
    
    start_ts = time.time()
    session = "SESSION_001"
    
    base_price = 4500.00
    ticks_to_feed = [
        TickData(start_ts + i * 0.1, session, base_price + np.sin(i / 5.0) * 2.0, 10.0 + (i % 3) * 5.0)
        for i in range(60)
    ]
    
    breakout_start_ts = start_ts + 6.0
    ticks_to_feed += [
        TickData(breakout_start_ts + i * 0.1, session, base_price + 10.0 + (i * 0.5), 25.0)
        for i in range(30)
    ]

    print(f"Injecting {len(ticks_to_feed)} synthetic systemic structural tick movements...")
    for tick in ticks_to_feed:
        await engine.ingest_tick(tick)
        
    print(f"\nIngestion Sequence Complete. Total logged journal actions: {len(engine.journal.events)}")
    for ev in engine.journal.events:
        print(f"  [Tick #{ev.tick_index} | {ev.source_component} -> {ev.event_type}]: {ev.reason}")

if __name__ == "__main__":
    asyncio.run(main())