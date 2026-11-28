import { useEffect, useRef, useState } from "react";

const TERMINAL = ["done", "failed", "canceled"];

// 场景三：会议转录。
// 真实能力只有「抽 16k 音轨」；转写引擎不在本版本，因此不做假字幕、不做假进度，
// 改用明确标注的预置演示 + 说明。
const SAMPLE = [
  { t: "00:00:03", who: "教师", text: "上一节课我们讲到，主人公的处境其实是被环境推着走的。" },
  { t: "00:00:14", who: "学生", text: "老师，那他后来为什么不解释呢？" },
  { t: "00:00:19", who: "教师", text: "这是关键——他不解释，恰恰是因为解释本身也需要一个被承认的身份。" },
  { t: "00:00:41", who: "学生", text: "所以沉默是他唯一能保住的东西？" },
  { t: "00:00:47", who: "教师", text: "可以这么理解，但要注意作者没有把这一点写成赞美。" },
];

export default function Meeting() {
  const [file, setFile] = useState(null);
  const [job, setJob] = useState(null);
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  const timerRef = useRef(0);

  useEffect(() => () => clearInterval(timerRef.current), []);

  const stopPoll = () => {
    if (timerRef.current) clearInterval(timerRef.current);
    timerRef.current = 0;
  };

  const upload = async () => {
    if (!file) return;
    setErr("");
    setJob(null);
    setBusy(true);
    const fd = new FormData();
    fd.append("file", file);
    try {
      const r = await fetch("/api/media/import", { method: "POST", body: fd });
      const d = await r.json();
      if (!r.ok) throw new Error(d.error || `HTTP ${r.status}`);
      stopPoll();
      timerRef.current = setInterval(async () => {
        try {
          const j = await (await fetch(`/api/jobs/${d.job_id}`)).json();
          setJob(j);
          if (TERMINAL.includes(j.status)) {
            stopPoll();
            setBusy(false);
            if (j.status === "failed") setErr(j.error || "音轨提取失败");
          }
        } catch (e) {
          stopPoll();
          setBusy(false);
          setErr(`轮询失败：${e.message}`);
        }
      }, 500);
    } catch (e) {
      setBusy(false);
      setErr(`上传失败：${e.message || e}`);
    }
  };

  const pct = job?.progress != null ? Math.round(job.progress * 100) : 0;

  return (
    <div className="s1">
      <header className="s1-head">
        <h1>会议转录</h1>
        <p>
          目标形态是「原声 + 说话人分离 + 转写」。本版本<span style={{ color: "var(--mag-ink)" }}>尚未接入转写与说话人分离引擎</span>，
          因此这一格只提供两件真实的东西：把会议录音抽成 16k 单轨，以及一段明确标注的预置演示，
          用来说明最终的界面形态。
        </p>
      </header>

      <div className="s1-card">
        <div className="s1-warn">
          能力状态：转写引擎未接入。本页不会生成字幕，也不会对上传内容给出任何识别结果——
          下面是固定演示样本，不是对你上传文件的转写。
        </div>

        <h3 className="s1-h3">① 上传会议录音（只做音轨提取）</h3>
        <label className="s1-drop">
          <input
            type="file"
            accept="audio/*,video/*,.wav,.mp3,.m4a,.mp4,.flac,.ogg,.aac,.mkv"
            onChange={(e) => setFile(e.target.files?.[0] || null)}
            disabled={busy}
          />
          {file ? `${file.name} · ${(file.size / 1024 / 1024).toFixed(1)}MB` : "点击选择会议录音 / 录像（≤30 分钟）"}
        </label>
        <div className="s1-row">
          <button className="s1-btn" onClick={upload} disabled={!file || busy}>
            抽取 16k 音轨
          </button>
          {job && (
            <span className="s1-meta" style={{ alignSelf: "center" }}>
              {job.status === "done"
                ? `已得到 ${job.artifacts?.duration_s ?? "?"}s 音轨`
                : job.status === "failed"
                  ? "提取失败"
                  : `处理中 ${pct}%`}
            </span>
          )}
        </div>
        {job?.status !== "done" && job && (
          <div className="s1-progress">
            <div className="s1-bar"><i style={{ width: `${pct}%` }} /></div>
          </div>
        )}
        {job?.status === "done" && job.artifacts?.audio_path && (
          <div className="s1-out">
            <audio controls src={`/api/jobs/${job.id}/audio`} />
            <a className="s1-btn ghost" href={`/api/jobs/${job.id}/audio`} download>
              下载 16k 音轨
            </a>
          </div>
        )}
        {err && <div className="s1-err">{err}</div>}

        <hr className="s1-sep" />

        <h3 className="s1-h3">② 最终形态演示（预置样本，非本次生成）</h3>
        <div className="s1-kv">
          <span>样本来源</span>
          <b>固定演示文本（人工标注）</b>
          <span>是否由上传文件生成</span>
          <b>否</b>
        </div>
        <ul className="s1-transcript">
          {SAMPLE.map((s) => (
            <li key={s.t}>
              <span className="s1-ts">{s.t}</span>
              <span className={`s1-who ${s.who === "教师" ? "t" : "s"}`}>{s.who}</span>
              <span>{s.text}</span>
            </li>
          ))}
        </ul>

        <p className="s1-note">
          为什么不直接上模型：此前实测中，把课堂混音直接过声纹提取再转写，角色级 CER 劣化 +8.76pp；
          正确形态是「原声 + 说话人分离 + 转写」，而分离与识别引擎尚未打包进本版本。
          现场演示将以预录视频呈现这一形态，并明确标注为预录，不冒充实时结果。
          <br />
          接口与任务队列已复用场景一/二：接入转写引擎时只需新增一个 job 类型，不需要改本页交互。
        </p>
      </div>
    </div>
  );
}
