import { useEffect, useRef, useState } from "react";

const TERMINAL = ["done", "failed", "canceled"];

function fmtDur(s) {
  if (!s && s !== 0) return "–";
  const m = Math.floor(s / 60);
  const r = Math.round(s % 60);
  return m ? `${m} 分 ${r} 秒` : `${r} 秒`;
}

// 场景一：上传 → 抽 16k 单声道 → 选注册 → 声纹提取
// 注意：声纹提取是「一个任务 = 一个连续推理」，不支持断点续跑。
export default function LongAudio() {
  const [file, setFile] = useState(null);
  const [job, setJob] = useState(null);       // 音轨提取 job
  const [tseJob, setTseJob] = useState(null); // 声纹提取 job
  const [regs, setRegs] = useState([]);
  const [regId, setRegId] = useState("");
  const [err, setErr] = useState("");
  const [ff, setFf] = useState(null);
  const [busy, setBusy] = useState(false);
  const timerRef = useRef(0);

  useEffect(() => {
    fetch("/api/media/check")
      .then((r) => r.json())
      .then(setFf)
      .catch(() => setFf({ ok: false, hint: "无法连接服务，请确认后端已启动" }));
    fetch("/api/registrations")
      .then((r) => r.json())
      .then((d) => {
        const list = d.registrations || [];
        setRegs(list);
        if (list[0]) setRegId(list[0].id);
      })
      .catch(() => {});
    return () => clearInterval(timerRef.current);
  }, []);

  const stopPoll = () => {
    if (timerRef.current) clearInterval(timerRef.current);
    timerRef.current = 0;
  };

  const pollJob = (id, setter, onDone) => {
    stopPoll();
    timerRef.current = setInterval(async () => {
      try {
        const j = await (await fetch(`/api/jobs/${id}`)).json();
        setter(j);
        if (TERMINAL.includes(j.status)) {
          stopPoll();
          setBusy(false);
          if (j.status === "failed") setErr(j.error || "处理失败");
          if (j.status === "canceled") setErr("已取消；声纹提取不支持断点续跑，重新开始需从头处理。");
          if (j.status === "done" && onDone) onDone(j);
        }
      } catch (e) {
        stopPoll();
        setBusy(false);
        setErr(`轮询失败：${e.message}`);
      }
    }, 500);
  };

  const upload = async () => {
    if (!file) return;
    setErr("");
    setJob(null);
    setTseJob(null);
    setBusy(true);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const r = await fetch("/api/media/import", { method: "POST", body: fd });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
      setJob({ id: data.job_id, status: data.status, progress: 0 });
      pollJob(data.job_id, setJob);
    } catch (e) {
      setBusy(false);
      setErr(e.message);
    }
  };

  const startTse = async () => {
    if (!job || job.status !== "done") return;
    setErr("");
    setTseJob(null);
    setBusy(true);
    try {
      const q = regId ? `?enroll_id=${encodeURIComponent(regId)}` : "";
      const r = await fetch(`/api/jobs/${job.id}/extract${q}`, { method: "POST" });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
      setTseJob({ id: data.job_id, status: data.status, progress: 0 });
      pollJob(data.job_id, setTseJob);
    } catch (e) {
      setBusy(false);
      setErr(e.message);
    }
  };

  const cancel = async () => {
    const cur = tseJob && !TERMINAL.includes(tseJob.status) ? tseJob : job;
    if (!cur) return;
    try {
      const r = await fetch(`/api/jobs/${cur.id}/cancel`, { method: "POST" });
      const j = await r.json();
      if (cur === tseJob) setTseJob(j);
      else setJob(j);
    } catch (e) {
      setErr(e.message);
    }
  };

  const pct = (j) => Math.round((j?.progress || 0) * 100);
  const audioDone = job?.artifacts?.audio_path ? `/api/jobs/${job.id}/audio` : "";
  const tseDone = tseJob?.status === "done" ? `/api/jobs/${tseJob.id}/audio` : "";
  const running = busy;

  return (
    <div className="s1">
      <header className="s1-head">
        <h1>长音频 / 视频提取</h1>
        <p>
          上传课堂或会议录像，抽 16 kHz 单声道音轨后按注册声纹提取目标人。
          单文件 ≤30 分钟、≤200 MB。
        </p>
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
              setTseJob(null);
              setErr("");
            }}
          />
          <span>{file ? file.name : "选择视频或音频文件（mp4 / mov / m4a / wav / mp3 / flac）"}</span>
        </label>

        <div className="s1-row">
          <button className="s1-btn" disabled={!file || running || (ff && !ff.ok)} onClick={upload}>
            {job && !running && job.status === "done" ? "重新提取音轨" : "开始提取音轨"}
          </button>
          {running && (
            <button className="s1-btn ghost" onClick={cancel}>
              取消
            </button>
          )}
        </div>

        {job && (
          <div className="s1-progress">
            <div className="s1-bar">
              <i style={{ width: `${pct(job)}%` }} />
            </div>
            <span className="s1-meta">
              音轨 · {job.status === "done" ? "完成" : job.status} · {pct(job)}%
            </span>
          </div>
        )}

        {job?.status === "done" && (
          <div className="s1-out">
            <audio controls src={audioDone} />
            <p className="s1-meta">
              原始音轨 {fmtDur(job.artifacts?.duration_s)} · 16 kHz 单声道
            </p>

            <hr className="s1-sep" />

            <div className="s1-row">
              <label className="s1-field">
                <span>注册声纹</span>
                <select value={regId} onChange={(e) => setRegId(e.target.value)}>
                  {regs.length === 0 && <option value="">（无注册，使用演示声纹）</option>}
                  {regs.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.name} · {r.seconds ? `${r.seconds.toFixed(1)}s` : "?"}
                    </option>
                  ))}
                </select>
              </label>
              <button
                className="s1-btn"
                disabled={running || (tseJob && !TERMINAL.includes(tseJob.status))}
                onClick={startTse}
              >
                开始声纹提取
              </button>
            </div>

            {tseJob && (
              <div className="s1-progress">
                <div className="s1-bar">
                  <i style={{ width: `${pct(tseJob)}%` }} />
                </div>
                <span className="s1-meta">
                  声纹提取 · {tseJob.status === "done" ? "完成" : tseJob.status} · {pct(tseJob)}%
                </span>
              </div>
            )}

            {tseDone && (
              <>
                <audio controls src={tseDone} />
                <a className="s1-btn ghost" href={tseDone} download>
                  下载提取结果
                </a>
                <p className="s1-meta">
                  RTF {tseJob.artifacts?.rtf?.toFixed?.(3) ?? "–"} · 计算{" "}
                  {tseJob.artifacts?.compute_s?.toFixed?.(1) ?? "–"} s
                </p>
              </>
            )}

            <p className="s1-note">
              ⚠ 声纹提取是一次连续推理：<b>中途取消或服务中断后无法断点续跑</b>，重新开始会从文件头处理。
              处理期间进度条持续前进即正常，请勿关闭页面或重启服务。
            </p>
          </div>
        )}

        {err && <div className="s1-err">{err}</div>}
      </div>
    </div>
  );
}
