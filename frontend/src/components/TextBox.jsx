export default function TextBox({ flag, title, text, partial, className }) {
  return (
    <div className={`text-box ${className}`}>
      <h3>
        {flag} {title}
      </h3>
      <div className="content">
        {text && <div className="current">{text}</div>}
        {partial && <div className="partial">{partial}</div>}
        {!text && !partial && <span className="placeholder">…</span>}
      </div>
    </div>
  );
}
