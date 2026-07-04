export default function LanguageSelector({
  languages,
  srcLang,
  tgtLang,
  onSrcChange,
  onTgtChange,
  onSwap,
  disabled,
}) {
  return (
    <div className="lang-selector">
      <select
        className="lang-select"
        value={srcLang}
        onChange={(e) => onSrcChange(e.target.value)}
        disabled={disabled}
      >
        {languages.map((l) => (
          <option key={l.code} value={l.code}>
            {l.name}
          </option>
        ))}
      </select>

      <button
        className="swap-btn"
        onClick={onSwap}
        disabled={disabled}
        title="Swap languages"
      >
        ⇄
      </button>

      <select
        className="lang-select"
        value={tgtLang}
        onChange={(e) => onTgtChange(e.target.value)}
        disabled={disabled}
      >
        {languages.map((l) => (
          <option key={l.code} value={l.code}>
            {l.name}
          </option>
        ))}
      </select>
    </div>
  );
}
