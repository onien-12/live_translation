const STATUS_LABELS = {
  idle: "Остановлено",
  connected: "Подключено",
  listening: "Готово. Говорите!",
  transcribing: "Распознавание...",
  error: "Ошибка",
  stopped: "Остановлено",
};

const STATUS_HINTS = {
  idle: "",
  connected: "говорите",
  listening: "пауза → перевод",
  transcribing: "подождите",
  error: "",
  stopped: "",
};

export default function StatusBar({ status, queueCount }) {
  const state = status.state;
  const label = status.message
    ? `Ошибка: ${status.message}`
    : STATUS_LABELS[state] || state;

  let hint = STATUS_HINTS[state] || "";
  if (queueCount > 1) hint = `в очереди: ${queueCount}`;

  return (
    <div className="status-bar">
      <div className={`status-dot ${state}`} />
      <div className="status-text">{label}</div>
      <div className="status-hint">{hint}</div>
    </div>
  );
}
