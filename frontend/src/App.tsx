import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent, type DragEvent, type FormEvent } from 'react'
import './App.css'

type HealthResponse = { status: string; message?: string }
type ClassificationResponse = {
  predicted_class: string
  defect_probability: number
  no_anomaly_probability: number
  threshold: number
}
type PowerRequest = {
  plant_id: number
  irradiation: number
  ambient_temp: number
  module_temp: number
  hour: number
  defect_area_ratio: number
  severity_index: number
}
type PowerResponse = {
  healthy_dc_power_kw: number
  degraded_dc_power_kw: number
  power_loss_kw: number
}
type InspectionRecord = {
  id: number
  filename: string
  preview: string
  prediction: ClassificationResponse
  createdAt: string
}
type FormState = {
  plantId: string
  irradiation: string
  ambientTemp: string
  moduleTemp: string
  hour: string
  defectAreaRatio: string
  severityIndex: string
  tariff: string
  sunHours: string
}

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '')
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024

const initialForm: FormState = {
  plantId: '1',
  irradiation: '0.65',
  ambientTemp: '30',
  moduleTemp: '45',
  hour: '12',
  defectAreaRatio: '0.08',
  severityIndex: '0.50',
  tariff: '6.50',
  sunHours: '5.5',
}

function Icon({ name, size = 18 }: { name: 'sun' | 'upload' | 'activity' | 'chart' | 'shield' | 'arrow' | 'file' | 'check' | 'alert' | 'leaf' | 'clock' | 'zap'; size?: number }) {
  const common = { width: size, height: size, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', strokeWidth: 1.7, strokeLinecap: 'round' as const, strokeLinejoin: 'round' as const, 'aria-hidden': true as const }
  const paths = {
    sun: <><circle cx="12" cy="12" r="4" /><path d="M12 2v2m0 16v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42" /></>,
    upload: <><path d="M12 16V4m-4 4 4-4 4 4" /><path d="M4 16.5v2A1.5 1.5 0 0 0 5.5 20h13a1.5 1.5 0 0 0 1.5-1.5v-2" /></>,
    activity: <><path d="M3 12h4l2.2-6 4.1 12 2.2-6H21" /></>,
    chart: <><path d="M4 19V5m0 14h17" /><path d="m7 15 4-4 3 2 5-6" /></>,
    shield: <><path d="M12 3 20 6v5c0 5-3.4 8.2-8 10-4.6-1.8-8-5-8-10V6l8-3Z" /><path d="m9 12 2 2 4-4" /></>,
    arrow: <><path d="M5 12h14m-6-6 6 6-6 6" /></>,
    file: <><path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9Z" /><path d="M14 3v6h6M8 14h8m-8 4h8" /></>,
    check: <path d="m5 12 4 4L19 6" />,
    alert: <><path d="M12 3 2.8 19a1.2 1.2 0 0 0 1 1.8h16.4a1.2 1.2 0 0 0 1-1.8L12 3Z" /><path d="M12 9v4m0 3h.01" /></>,
    leaf: <><path d="M20 4c-8 0-14 3-14 10a6 6 0 0 0 6 6c7 0 8-8 8-16Z" /><path d="M4 21c2-5 6-8 12-11" /></>,
    clock: <><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3 2" /></>,
    zap: <path d="m13 2-3 9h7l-6 11 1-9H5l8-11Z" />,
  }
  return <svg {...common}>{paths[name]}</svg>
}

function formatPercent(value: number) {
  return `${(value * 100).toFixed(1)}%`
}

function formatKw(value: number) {
  return `${value.toLocaleString('en-IN', { maximumFractionDigits: 2, minimumFractionDigits: 2 })} kW`
}

function App() {
  const [apiHealth, setApiHealth] = useState<'checking' | 'online' | 'offline'>('checking')
  const [apiMessage, setApiMessage] = useState('Checking FastAPI service…')
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [isDragging, setIsDragging] = useState(false)
  const [isClassifying, setIsClassifying] = useState(false)
  const [classification, setClassification] = useState<ClassificationResponse | null>(null)
  const [classificationError, setClassificationError] = useState('')
  const [history, setHistory] = useState<InspectionRecord[]>([])
  const [form, setForm] = useState<FormState>(initialForm)
  const [powerResult, setPowerResult] = useState<PowerResponse | null>(null)
  const [powerError, setPowerError] = useState('')
  const [isForecasting, setIsForecasting] = useState(false)
  const [activeSection, setActiveSection] = useState<'overview' | 'inspection' | 'forecast'>('overview')
  const fileInputRef = useRef<HTMLInputElement>(null)

  const checkHealth = useCallback(async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/health`)
      if (!response.ok) throw new Error(`Health check returned HTTP ${response.status}`)
      const body = (await response.json()) as HealthResponse
      setApiHealth('online')
      setApiMessage(body.message || 'FastAPI is responding normally.')
    } catch (error) {
      setApiHealth('offline')
      setApiMessage(error instanceof Error ? error.message : 'Unable to reach FastAPI.')
    }
  }, [])

  useEffect(() => {
    void checkHealth()
    const interval = window.setInterval(() => void checkHealth(), 30000)
    return () => window.clearInterval(interval)
  }, [checkHealth])

  const setFile = (file?: File) => {
    if (!file) return
    setClassification(null)
    setClassificationError('')
    if (!['image/jpeg', 'image/png'].includes(file.type)) {
      setSelectedFile(null)
      setPreviewUrl('')
      setClassificationError('Please select a JPEG or PNG image.')
      return
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setSelectedFile(null)
      setPreviewUrl('')
      setClassificationError('The image exceeds the 10 MB upload limit.')
      return
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setSelectedFile(file)
    setPreviewUrl(URL.createObjectURL(file))
  }

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => setFile(event.target.files?.[0])
  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setIsDragging(false)
    setFile(event.dataTransfer.files?.[0])
  }

  const runClassification = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    if (!selectedFile) {
      setClassificationError('Choose a thermal image before running the inspection.')
      return
    }
    setIsClassifying(true)
    setClassificationError('')
    setClassification(null)
    try {
      const body = new FormData()
      body.append('file', selectedFile)
      const response = await fetch(`${API_BASE_URL}/predict/classify`, { method: 'POST', body })
      const payload = await response.json().catch(() => ({}))
      if (!response.ok) throw new Error(payload.detail || `Classification failed (HTTP ${response.status}).`)
      const result = payload as ClassificationResponse
      setClassification(result)
      setHistory((current) => [{
        id: Date.now(),
        filename: selectedFile.name,
        preview: previewUrl,
        prediction: result,
        createdAt: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      }, ...current].slice(0, 5))
      setPreviewUrl('')
      setSelectedFile(null)
      if (fileInputRef.current) fileInputRef.current.value = ''
    } catch (error) {
      setClassificationError(error instanceof Error ? error.message : 'Classification request failed.')
    } finally {
      setIsClassifying(false)
    }
  }

  const updateForm = (key: keyof FormState, value: string) => setForm((current) => ({ ...current, [key]: value }))

  const runForecast = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setIsForecasting(true)
    setPowerError('')
    setPowerResult(null)
    const request: PowerRequest = {
      plant_id: Number(form.plantId),
      irradiation: Number(form.irradiation),
      ambient_temp: Number(form.ambientTemp),
      module_temp: Number(form.moduleTemp),
      hour: Number(form.hour),
      defect_area_ratio: Number(form.defectAreaRatio),
      severity_index: Number(form.severityIndex),
    }
    if (request.defect_area_ratio === 0 && request.severity_index !== 0) {
      setPowerError('For a healthy scenario, set both defect area ratio and severity index to 0.')
      setIsForecasting(false)
      return
    }
    if (request.defect_area_ratio > 0 && request.severity_index === 0) {
      setPowerError('For a defect scenario, severity index must be greater than 0.')
      setIsForecasting(false)
      return
    }
    try {
      const response = await fetch(`${API_BASE_URL}/predict/power`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      })
      const payload = await response.json().catch(() => ({}))
      if (!response.ok) throw new Error(payload.detail || `Power estimate failed (HTTP ${response.status}).`)
      setPowerResult(payload as PowerResponse)
    } catch (error) {
      setPowerError(error instanceof Error ? error.message : 'Power estimate request failed.')
    } finally {
      setIsForecasting(false)
    }
  }

  const financialImpact = useMemo(() => {
    if (!powerResult) return null
    const hours = Number(form.sunHours)
    const tariff = Number(form.tariff)
    if (!Number.isFinite(hours) || !Number.isFinite(tariff) || hours < 0 || tariff < 0) return null
    const energy = powerResult.power_loss_kw * hours
    return { energy, revenue: energy * tariff }
  }, [form.sunHours, form.tariff, powerResult])

  const defectDetected = classification?.predicted_class.toLowerCase().includes('defect') ?? false
  const confidenceValue = classification
    ? (defectDetected ? classification.defect_probability : classification.no_anomaly_probability)
    : 0

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#overview" onClick={() => setActiveSection('overview')} aria-label="SolarScope home">
          <span className="brand-mark"><Icon name="sun" size={20} /></span>
          <span>Solar<span className="brand-light">Scope</span></span>
        </a>
        <div className="topbar-meta">
          <span className="project-chip">PROJECT 121</span>
          <span className="meta-divider" />
          <span className="project-chip">TEAM 85</span>
          <span className={`api-pill ${apiHealth}`} title={apiMessage}><span className="status-dot" />{apiHealth === 'checking' ? 'CHECKING API' : apiHealth === 'online' ? 'API ONLINE' : 'API OFFLINE'}</span>
        </div>
      </header>

      <div className="workspace">
        <aside className="sidebar">
          <div className="sidebar-label">WORKSPACE</div>
          <button className={`nav-item ${activeSection === 'overview' ? 'active' : ''}`} onClick={() => { setActiveSection('overview'); document.getElementById('overview')?.scrollIntoView({ behavior: 'smooth' }) }}><span className="nav-icon"><Icon name="chart" /></span>Overview</button>
          <button className={`nav-item ${activeSection === 'inspection' ? 'active' : ''}`} onClick={() => { setActiveSection('inspection'); document.getElementById('inspection')?.scrollIntoView({ behavior: 'smooth' }) }}><span className="nav-icon"><Icon name="sun" /></span>Thermal inspection</button>
          <button className={`nav-item ${activeSection === 'forecast' ? 'active' : ''}`} onClick={() => { setActiveSection('forecast'); document.getElementById('forecast')?.scrollIntoView({ behavior: 'smooth' }) }}><span className="nav-icon"><Icon name="activity" /></span>Power estimate</button>
          <div className="sidebar-divider" />
          <div className="sidebar-label">MODEL STATUS</div>
          <div className="model-status"><span className="model-status-icon cnn">C</span><div><strong>CNN classifier</strong><small>PyTorch · Binary</small></div><span className="mini-status ready" /></div>
          <div className="model-status"><span className="model-status-icon xgb">X</span><div><strong>XGBoost</strong><small>Regression estimator</small></div><span className="mini-status ready" /></div>
          <div className="model-status"><span className="model-status-icon unet">U</span><div><strong>U-Net</strong><small>Segmentation pending</small></div><span className="mini-status pending" /></div>
          <div className="sidebar-spacer" />
          <div className="sidebar-foot"><span className="sidebar-foot-icon"><Icon name="shield" size={16} /></span><p><strong>Decision support prototype</strong><small>Model outputs require field verification.</small></p></div>
        </aside>

        <main className="main-content" id="overview">
          <section className="page-heading">
            <div>
              <div className="eyebrow"><span className="eyebrow-line" /> SOLAR ASSET INTELLIGENCE / FIELD WORKSPACE</div>
              <h1>Monitor the signal.<br /><em>Protect the output.</em></h1>
              <p className="heading-copy">Screen infrared module imagery and estimate the difference between healthy and degraded DC output using operating-condition inputs.</p>
            </div>
            <div className="heading-side"><span className="heading-number">01</span><span className="heading-side-caption">INSPECTION<br />WORKSPACE</span></div>
          </section>

          <section className="kpi-grid" aria-label="Current system indicators">
            <article className="kpi-card"><div className="kpi-top"><span>API SERVICE</span><span className={`kpi-symbol ${apiHealth}`}><Icon name="activity" size={16} /></span></div><div className="kpi-value api-value">{apiHealth === 'online' ? 'Online' : apiHealth === 'offline' ? 'Offline' : 'Checking'}</div><div className="kpi-foot">{apiHealth === 'online' ? 'FastAPI health check passed' : apiHealth === 'offline' ? 'Check backend process and URL' : 'Waiting for health response'}</div></article>
            <article className="kpi-card"><div className="kpi-top"><span>SESSION SCANS</span><span className="kpi-symbol"><Icon name="file" size={16} /></span></div><div className="kpi-value">{history.length.toString().padStart(2, '0')}</div><div className="kpi-foot">Images screened in this session</div></article>
            <article className="kpi-card"><div className="kpi-top"><span>LATEST CLASSIFICATION</span><span className="kpi-symbol"><Icon name="shield" size={16} /></span></div><div className="kpi-value kpi-text">{classification?.predicted_class || 'Awaiting scan'}</div><div className="kpi-foot">{classification ? `Confidence ${formatPercent(confidenceValue)}` : 'Run a CNN inspection to populate'}</div></article>
            <article className="kpi-card kpi-card-accent"><div className="kpi-top"><span>ESTIMATED POWER LOSS</span><span className="kpi-symbol accent-symbol"><Icon name="zap" size={16} /></span></div><div className="kpi-value">{powerResult ? formatKw(powerResult.power_loss_kw) : '—'}</div><div className="kpi-foot">{powerResult ? 'From latest XGBoost estimate' : 'Awaiting operating-condition inputs'}</div></article>
          </section>

          <section className="section-block" id="inspection">
            <div className="section-heading"><div><div className="section-kicker">01 / COMPUTER VISION</div><h2>Thermal image screening</h2><p>Upload one infrared module image for binary defect classification.</p></div><span className="model-tag">PYTORCH · CNN</span></div>
            <div className="inspection-layout">
              <form className="upload-panel" onSubmit={runClassification}>
                <div
                  className={`dropzone ${isDragging ? 'dragging' : ''} ${previewUrl ? 'has-preview' : ''}`}
                  onDragOver={(event) => { event.preventDefault(); setIsDragging(true) }}
                  onDragLeave={() => setIsDragging(false)}
                  onDrop={handleDrop}
                  onClick={() => fileInputRef.current?.click()}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') fileInputRef.current?.click() }}
                >
                  <input ref={fileInputRef} type="file" accept="image/jpeg,image/png,.jpg,.jpeg,.png" onChange={handleFileChange} hidden />
                  {previewUrl ? <img className="upload-preview" src={previewUrl} alt="Selected solar thermal image preview" /> : <div className="dropzone-empty"><span className="upload-icon"><Icon name="upload" size={25} /></span><strong>Drop an inspection image here</strong><span>or <b>browse files</b> from your device</span><small>JPEG or PNG · up to 10 MB</small></div>}
                </div>
                <div className="upload-meta-row"><div className="selected-file">{selectedFile ? <><Icon name="file" size={15} /><span>{selectedFile.name}</span><small>{(selectedFile.size / 1024).toFixed(0)} KB</small></> : <span className="muted-inline">No image selected</span>}</div><span className="input-hint">IMAGE-LEVEL CLASSIFICATION</span></div>
                {classificationError && <div className="inline-error"><Icon name="alert" size={16} />{classificationError}</div>}
                <div className="upload-actions"><button className="button-secondary" type="button" onClick={(event) => { event.stopPropagation(); fileInputRef.current?.click() }}>Choose image</button><button className="button-primary" type="submit" disabled={!selectedFile || isClassifying || apiHealth === 'offline'}>{isClassifying ? 'Analysing…' : 'Run inspection'} <Icon name="arrow" size={16} /></button></div>
              </form>

              <aside className="result-panel">
                <div className="result-panel-top"><span className="section-kicker">LATEST MODEL RESPONSE</span><span className={`response-state ${classification ? 'complete' : ''}`}><span />{classification ? 'RESULT RECEIVED' : 'NO RESULT YET'}</span></div>
                {classification ? <>
                  <div className="result-title-row"><div><span className="result-overline">PREDICTED CLASS</span><h3 className={defectDetected ? 'defect-text' : 'normal-text'}>{classification.predicted_class}</h3></div><div className={`result-grade ${defectDetected ? 'grade-defect' : 'grade-normal'}`}>{defectDetected ? 'REVIEW' : 'CLEAR'}</div></div>
                  <div className="confidence-line"><span>Class confidence</span><strong>{formatPercent(confidenceValue)}</strong></div>
                  <div className="confidence-track"><span style={{ width: `${Math.max(0, Math.min(100, confidenceValue * 100))}%` }} /></div>
                  <div className="probability-list"><div><span>Defect probability</span><strong>{formatPercent(classification.defect_probability)}</strong></div><div className="prob-track"><span className="defect-fill" style={{ width: `${Math.max(0, Math.min(100, classification.defect_probability * 100))}%` }} /></div><div><span>No-anomaly probability</span><strong>{formatPercent(classification.no_anomaly_probability)}</strong></div><div className="prob-track"><span className="normal-fill" style={{ width: `${Math.max(0, Math.min(100, classification.no_anomaly_probability * 100))}%` }} /></div></div>
                  <div className="threshold-note">Decision threshold: <b>{formatPercent(classification.threshold)}</b></div>
                </> : <div className="empty-result"><span className="empty-result-icon"><Icon name="activity" size={23} /></span><h3>Awaiting inspection</h3><p>Your CNN prediction and class probabilities will appear here after the image is processed.</p></div>}
                <div className="result-disclaimer"><Icon name="alert" size={15} /><span>Screening signal only. Confirm suspected issues with qualified field inspection and calibrated thermography.</span></div>
              </aside>
            </div>
          </section>

          <section className="segmentation-notice">
            <div className="segmentation-mark">U</div><div><strong>Pixel-level defect localization is not active yet.</strong><p>The current repository does not contain a trained U-Net checkpoint or verified pixel masks. This dashboard will not draw an artificial segmentation overlay.</p></div><span className="pending-badge">PENDING</span>
          </section>

          <section className="section-block forecast-section" id="forecast">
            <div className="section-heading"><div><div className="section-kicker">02 / PERFORMANCE ESTIMATION</div><h2>Healthy vs. degraded output</h2><p>Run the XGBoost estimator with plant telemetry and defect scenario inputs.</p></div><span className="model-tag model-tag-dark">XGBOOST · REGRESSION</span></div>
            <div className="forecast-layout">
              <form className="forecast-form" onSubmit={runForecast}>
                <div className="form-topline"><strong>Operating conditions</strong><span>EDITABLE DEMO INPUTS</span></div>
                <p className="form-intro">Replace these starting values with site telemetry before interpreting the estimate.</p>
                <div className="form-grid">
                  <label>Plant ID<select value={form.plantId} onChange={(e) => updateForm('plantId', e.target.value)}><option value="1">Plant 1</option><option value="2">Plant 2</option></select></label>
                  <label>Hour of day<input type="number" min="0" max="23" value={form.hour} onChange={(e) => updateForm('hour', e.target.value)} required /></label>
                  <label>Solar irradiation<input type="number" min="0" step="0.001" value={form.irradiation} onChange={(e) => updateForm('irradiation', e.target.value)} required /><small>Dataset unit</small></label>
                  <label>Ambient temperature<input type="number" step="0.1" value={form.ambientTemp} onChange={(e) => updateForm('ambientTemp', e.target.value)} required /><small>°C</small></label>
                  <label>Module temperature<input type="number" step="0.1" value={form.moduleTemp} onChange={(e) => updateForm('moduleTemp', e.target.value)} required /><small>°C</small></label>
                  <label>Defect area ratio<input type="number" min="0" max="0.35" step="0.001" value={form.defectAreaRatio} onChange={(e) => updateForm('defectAreaRatio', e.target.value)} required /><small>0 to 0.35</small></label>
                  <label className="full-field">Severity index<input type="number" min="0" max="1" step="0.01" value={form.severityIndex} onChange={(e) => updateForm('severityIndex', e.target.value)} required /><small>0 = healthy · 1 = highest scenario severity</small></label>
                </div>
                {powerError && <div className="inline-error"><Icon name="alert" size={16} />{powerError}</div>}
                <button className="button-primary forecast-button" type="submit" disabled={isForecasting || apiHealth === 'offline'}>{isForecasting ? 'Calculating…' : 'Estimate power impact'} <Icon name="arrow" size={16} /></button>
              </form>

              <div className="forecast-result-card">
                <div className="forecast-result-header"><div><span className="section-kicker">MODEL OUTPUT</span><h3>Power comparison</h3></div><span className="round-chart-icon"><Icon name="chart" size={19} /></span></div>
                {powerResult ? <>
                  <div className="power-loss-highlight"><span>Estimated output difference</span><strong>{formatKw(powerResult.power_loss_kw)}</strong></div>
                  <div className="bar-chart">
                    <div className="bar-row"><div><span>Healthy baseline</span><strong>{formatKw(powerResult.healthy_dc_power_kw)}</strong></div><div className="bar-track"><span className="healthy-bar" style={{ width: `${powerResult.healthy_dc_power_kw > 0 ? 100 : 0}%` }} /></div></div>
                    <div className="bar-row"><div><span>Degraded scenario</span><strong>{formatKw(powerResult.degraded_dc_power_kw)}</strong></div><div className="bar-track"><span className="degraded-bar" style={{ width: `${powerResult.healthy_dc_power_kw > 0 ? Math.max(0, Math.min(100, powerResult.degraded_dc_power_kw / powerResult.healthy_dc_power_kw * 100)) : 0}%` }} /></div></div>
                  </div>
                  <div className="forecast-result-footer"><span><Icon name="check" size={14} /> API estimate received</span><button type="button" onClick={() => { setPowerResult(null); setPowerError('') }}>Clear result</button></div>
                </> : <div className="empty-forecast"><span className="empty-result-icon"><Icon name="chart" size={22} /></span><strong>No forecast calculated</strong><p>Complete the operating-condition form to request a healthy and degraded power estimate.</p></div>}
                <div className="model-caveat">This XGBoost model was trained with simulated defect-area, severity and degraded-power targets derived from a physics-inspired rule. Outputs are prototype estimates, not field-validated forecasts.</div>
              </div>
            </div>
          </section>

          <section className="lower-grid">
            <article className="history-card">
              <div className="lower-card-heading"><div><div className="section-kicker">SESSION RECORD</div><h2>Recent inspections</h2></div><span className="record-count">{history.length} / 5</span></div>
              {history.length ? <div className="history-list">{history.map((record) => <div className="history-row" key={record.id}><img src={record.preview} alt="Inspected thermal module" /><div className="history-details"><strong>{record.filename}</strong><span>{record.createdAt} · {record.prediction.predicted_class}</span></div><span className={`history-pill ${record.prediction.predicted_class.toLowerCase().includes('defect') ? 'review' : 'clear'}`}>{record.prediction.predicted_class}</span></div>)}</div> : <div className="history-empty"><Icon name="clock" size={19} /><span>Completed inspections from this browser session will be listed here.</span></div>}
            </article>
            <article className="maintenance-card">
              <div className="lower-card-heading"><div><div className="section-kicker">OPERATIONS</div><h2>Maintenance guidance</h2></div><span className="guidance-icon"><Icon name="leaf" size={18} /></span></div>
              {classification ? <div className="maintenance-guidance"><span className={`guidance-tag ${defectDetected ? 'guidance-review' : 'guidance-routine'}`}>{defectDetected ? 'FIELD REVIEW SUGGESTED' : 'ROUTINE MONITORING'}</span><p>{defectDetected ? 'The CNN classified this image as Defect. Review the module in the field, check nearby modules and electrical connections, and confirm with calibrated thermal inspection.' : 'The CNN classified this image as No-Anomaly. Continue routine monitoring and compare future scans under similar operating conditions.'}</p></div> : <div className="history-empty"><Icon name="shield" size={19} /><span>Guidance appears after a scan. Recommendations are advisory and require operator review.</span></div>}
              {powerResult && <div className="maintenance-power-note"><strong>Power estimate available</strong><span>Compare the estimated output difference against site SCADA readings before prioritising maintenance.</span></div>}
            </article>
          </section>

          <section className="financial-strip">
            <div className="financial-intro"><span className="financial-icon"><Icon name="chart" size={20} /></span><div><strong>Illustrative financial impact</strong><p>Derived locally from the XGBoost output and the assumptions below.</p></div></div>
            <label>Productive hours / day<input type="number" min="0" max="24" step="0.5" value={form.sunHours} onChange={(e) => updateForm('sunHours', e.target.value)} /></label>
            <label>Energy tariff (₹ / kWh)<input type="number" min="0" step="0.01" value={form.tariff} onChange={(e) => updateForm('tariff', e.target.value)} /></label>
            <div className="financial-value"><span>Indicative daily energy difference</span><strong>{financialImpact ? `${financialImpact.energy.toFixed(2)} kWh` : '—'}</strong></div>
            <div className="financial-value"><span>Indicative daily value at risk</span><strong>{financialImpact ? `₹${financialImpact.revenue.toLocaleString('en-IN', { maximumFractionDigits: 2 })}` : '—'}</strong></div>
          </section>
          <p className="financial-disclaimer">Financial values are simple scenario arithmetic, not a revenue forecast. They assume constant power difference over the entered productive hours.</p>

          <footer className="page-footer"><span>SolarScope · Project 121 · Team 85</span><span>PYTORCH / XGBOOST / FASTAPI</span><span>Prototype for academic demonstration</span></footer>
        </main>
      </div>
    </div>
  )
}

export default App
