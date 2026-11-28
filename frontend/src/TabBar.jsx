const TABS = [
  { id: "live", label: "实时提取" },
  { id: "long", label: "长音频" },
  { id: "meeting", label: "会议转录" },
  { id: "vmic", label: "虚拟麦克风" },
];

const PLACEHOLDER = {
  meeting: {
    title: "会议转录",
    body: "原声 + 说话人分离 + 字幕。当前版本仅保留入口，功能尚未接入。",
  },
  vmic: {
    title: "虚拟麦克风",
    body: "把提纯结果输出为系统麦克风，供 Zoom / 腾讯会议 / 录屏软件选用。当前版本仅保留入口，功能尚未接入。",
  },
};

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

export function ScenePlaceholder({ scene }) {
  const p = PLACEHOLDER[scene] || { title: "未命名场景", body: "" };
  return (
    <div className="s1">
      <header className="s1-head">
        <h1>{p.title}</h1>
        <p>{p.body}</p>
      </header>
      <div className="s1-card">
        <p className="s1-note">该场景尚未接入本版本，请使用「实时提取」或「长音频」。</p>
      </div>
    </div>
  );
}
