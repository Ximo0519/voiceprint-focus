const TABS = [
  { id: "live", label: "实时提取" },
  { id: "long", label: "长音频" },
  { id: "meeting", label: "会议转录" },
  { id: "vmic", label: "虚拟麦克风" },
];

export function TabBar({ scene, onChange }) {
  return (
    <nav className="shell-tabs" aria-label="场景切换">
      {TABS.map((t) => (
        <button
          key={t.id}
          className={`shell-tab ${scene === t.id ? "active" : ""}`}
          onClick={() => onChange(t.id)}
        >
          {t.label}
        </button>
      ))}
    </nav>
  );
}
