export default function Meter({ label, value, max, unit }) {
  const pct = Math.min(100, (value / max) * 100);
  const display =
    unit === "s" ? `${value.toFixed(1)}${unit}` : `${Math.round(pct)}${unit}`;

  return (
    <div className="meter-row">
      <div className="meter-label">{label}</div>
      <div className="meter-track">
        <div className="meter-fill" style={{ width: `${pct}%` }} />
      </div>
      <div className="meter-value">{display}</div>
    </div>
  );
}
