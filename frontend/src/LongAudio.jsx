import { useEffect, useRef, useState } from "react";

const TERMINAL = ["done", "failed", "canceled"];

// 场景一：上传视频/音频 → 服务端抽 16k 单声道 → 轮询 job → 在线播放与下载
export default function LongAudio() {
  const [file, setFile] = useState(null);
  const [job, setJob] = useState(null);
  const [err, setErr] = useState("");
  const [ff, setFf] = useState(null);
  const [busy, setBusy] = useState(false);
  const timerRef = useRef(0);

  useEffect(() => {
    fetch("/api/media/check")
      .then((r) => r.json())
      .then(setFf)
      .catch(() => setFf({ ok: false, hint: "无法连接服务，请确认后端已启动" }));
    return () => clearInterval(timerRef.current);
  }, []);

  const stopPoll = () => {
    if (timerRef.current) clearInterval(timerRef.current);
    timerRef.current = 0;
  };

  const poll = (id) => {
    stopPoll();
    timerRef.current = setInterval(async () => {
      try {
        const r = await fetch(`/api/jobs/${id}`);
        const j = await r.json();
        setJob(j);
        if (TERMINAL.includes(j.status)) {
          stopPoll();
          setBusy(false);
          if (j.status === "failed") setErr(j.error || "处理失败");
          if (j.status === "canceled") setErr("已取消");
        }
      } catch (e) {
        stopPoll();
        setBusy(false);
        setErr(`轮询失败：${e.message}`);
      }
    }, 500);
  };

  const start = async () => {
    if (!file) return;
    setErr("");
    setJob(null);
    setBusy(true);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const r = await fetch("/api/media/import", { method: "POST", body: fd });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
      setJob({ id: data.job_id, status: data.status, progress: 0 });
      poll(data.job_id);
    } catch (e) {
      setBusy(false);
      setErr(e.message);
    }
  };

  const cancel = async () => {
    if (!job) return;
    try {
      const r = await fetch(`/api/jobs/${job.id}/cancel`, { method: "POST" });
      setJob(await r.json());
    } catch (e) {
      setErr(e.message);
    }
  };

  const pct = Math.round((job?.progress || 0) * 100);
  const done = job?.status === "done";
  const audioUrl = done ? `/api/jobs/${job.id}/audio` : "";

  return (
    <div className="s1">
      <header className="s1-head">
        <h1>长音频 / 视频提取</h1>
        <p>上传课堂或会议录像，抽 16 kHz 单声道音轨后进入声纹提取。单文件 ≤30 分钟、≤200 MB。</p>
      </header>

      {ff && !ff.ok && <div className="s1-warn">⚠ {ff.hint}</div>}

      <div className="s1-card">
        <label className="s1-drop">
          <input
            type="file"
            accept=".mp4,.mov,.m4a,.wav,.mp3,.flac"
            onChange={(e) => {
              setFile(e.target.files?.[0] || null);
              setJob(null);
              setErr("");
            }}
          />
          <span>{file ? file.name : "选择视频或音频文件（mp4 / mov / m4a / wav / mp3 / flac）"}</span>
        </label>

        <div className="s1-row">
          <button className="s1-btn" disabled={!file || busy || (ff && !ff.ok)} onClick={start}>
            {busy ? "处理中…" : "开始提取音轨"}
          </button>
          {busy && (
            <button className="s1-btn ghost" onClick={cancel}>
              取消
            </button>
          )}
        </div>

        {job && (
          <div className="s1-progress">
            <div className="s1-bar">
              <i style={{ width: `${pct}%` }} />
            </div>
            <span className="s1-meta">
              {done ? "完成" : job.status === "running" ? "处理中" : job.status} · {pct}%
            </span>
          </div>
        )}

        {err && <div className="s1-err">{err}</div>}

        {done && (
          <div className="s1-out">
            <audio controls src={audioUrl} />
            <a className="s1-btn ghost" href={audioUrl} download>
              下载 WAV
            </a>
            <p className="s1-meta">
              时长 {job.artifacts?.duration_s?.toFixed?.(2) ?? "–"} s · 16 kHz 单声道
            </p>
          </div>
        )}
      </div>

      <p className="s1-note">
        说明：本页只做音轨提取与播放；“按声纹提取目标人”需先在实时页完成声纹注册。
      </p>
    </div>
  );
}
