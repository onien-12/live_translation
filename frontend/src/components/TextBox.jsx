export default function TextBox({ flag, title, text, className }) {
  return (
    <div className={`text-box ${className}`}>
      <h3>
        {flag} {title}
      </h3>
      <div className="content">{text}</div>
    </div>
  );
}
