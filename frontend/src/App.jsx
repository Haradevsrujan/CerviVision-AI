
import React, { useState, useEffect, useRef } from 'react'

import {
  Activity, UploadCloud, Brain, Cpu,
  ScanLine, Download, AlertTriangle,
  Loader2, CheckCircle2, RefreshCw,
  Image as ImageIcon, ShieldAlert
} from 'lucide-react'

const API = import.meta.env.VITE_API_URL
  || 'http://127.0.0.1:8000'

const percent = value =>
  `${(Number(value) * 100).toFixed(2)}%`

function Panel({ title, children }) {
  return (
    <section className="panel">
      <h2 className="section-title">{title}</h2>
      {children}
    </section>
  )
}

function ProbabilityBar({ label, value }) {
  return (
    <div className="mb-4">
      <div className="flex justify-between mb-2 text-sm">
        <span>{label}</span>
        <strong>{percent(value)}</strong>
      </div>
      <div className="h-2 bg-slate-100 rounded-full overflow-hidden">
        <div
          className="h-full bg-teal-600 rounded-full"
          style={{
            width: `${Math.max(0, Math.min(100, value * 100))}%`
          }}
        />
      </div>
    </div>
  )
}

function App() {

  const [health, setHealth] = useState(null)
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [dragging, setDragging] = useState(false)
  const [gradcam, setGradcam] = useState(true)

  const inputRef = useRef(null)

  // Backend connectivity

  async function checkHealth() {
    try {
      const response = await fetch(`${API}/health`)
      if (!response.ok) throw new Error()
      setHealth(await response.json())
    } catch {
      setHealth({ status: 'offline' })
    }
  }

  useEffect(() => {
    checkHealth()
    const timer = setInterval(checkHealth, 15000)
    return () => clearInterval(timer)
  }, [])

  // Image preview lifecycle

  useEffect(() => {
    if (!file) {
      setPreview(null)
      return
    }

    const url = URL.createObjectURL(file)
    setPreview(url)

    return () => URL.revokeObjectURL(url)
  }, [file])

  // Image validation

  function selectFile(selected) {

    if (!selected || loading) return

    setError('')
    setResult(null)

    if (!['image/jpeg', 'image/png', 'image/webp']
      .includes(selected.type)) {

      setError('Please select a JPEG, PNG or WEBP image.')
      return
    }

    if (selected.size > 10 * 1024 * 1024) {
      setError('Image must be smaller than 10 MB.')
      return
    }

    setFile(selected)
  }

  // Backend inference

  async function analyze() {

    if (!file || loading) return

    setLoading(true)
    setError('')
    setResult(null)

    try {

      const form = new FormData()
      form.append('file', file)

      const response = await fetch(
        `${API}/api/predict?include_gradcam=${gradcam}`,
        {
          method: 'POST',
          body: form
        }
      )

      const data = await response.json()

      if (!response.ok || !data.success) {

        throw new Error(
          typeof data.detail === 'string'
            ? data.detail
            : 'Image analysis failed.'
        )
      }

      setResult(data)

    } catch (err) {

      setError(
        err.message === 'Failed to fetch'
          ? 'Cannot connect to the backend. Start FastAPI first.'
          : err.message
      )

    } finally {

      setLoading(false)
    }
  }

  // Download report

  function downloadReport() {

    if (!result) return

    const blob = new Blob(
      [JSON.stringify(result.report, null, 2)],
      { type: 'application/json' }
    )

    const url = URL.createObjectURL(blob)

    const link = document.createElement('a')

    link.href = url
    link.download = 'cervical_analysis_report.json'
    link.click()

    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  function reset() {

    setFile(null)
    setResult(null)
    setError('')

    if (inputRef.current) inputRef.current.value = ''
  }

  const report = result?.report
  const classification = report?.classification
  const features = report?.segmentation?.features || []

  const ready = health?.status === 'ready'

  return (

    <div className="min-h-screen">

      <header className="bg-white border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-6 py-5 flex flex-wrap
          items-center justify-between gap-4">

          <div className="flex items-center gap-3">
            <div className="bg-teal-700 text-white p-3 rounded-xl">
              <Activity size={26} />
            </div>
            <div>
              <h1 className="text-xl font-bold text-slate-900">
                CerviVision AI
              </h1>
              <p className="text-xs text-slate-500">
                Cervical image analysis research system
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <span className={
              `text-xs font-medium px-3 py-2 rounded-full ${
                ready
                  ? 'bg-emerald-50 text-emerald-700'
                  : 'bg-slate-100 text-slate-600'
              }`
            }>
              {ready ? 'Backend online' : 'Backend unavailable'}
            </span>

            <button onClick={checkHealth} className="secondary">
              <RefreshCw size={16} />
            </button>
          </div>

        </div>
      </header>

      <main className="max-w-7xl mx-auto px-6 py-8">

        <div className="mb-6">
          <p className="text-sm font-semibold text-teal-700 mb-2">
            AI RESEARCH WORKSPACE
          </p>
          <h1 className="text-3xl font-bold tracking-tight">
            Colposcopy Image Analysis
          </h1>
          <p className="text-slate-500 mt-2">
            Multimodel classification, experimental segmentation
            and explainable AI.
          </p>
        </div>

        <div className="warning mb-6">
          <ShieldAlert className="shrink-0" size={22} />
          <div>
            <strong>Research use only</strong>
            <p className="text-sm mt-1">
              This prototype does not diagnose cervical cancer.
              Segmentation performance and clinical validity
              remain unconfirmed.
            </p>
          </div>
        </div>

        <div className="grid sm:grid-cols-3 gap-4 mb-6">

          <div className="stat">
            <Brain className="text-teal-700" />
            <p className="text-slate-500 text-sm mt-3">
              Loaded models
            </p>
            <h3>{health?.models_loaded ?? 0} / 4</h3>
          </div>

          <div className="stat">
            <Cpu className="text-teal-700" />
            <p className="text-slate-500 text-sm mt-3">
              Inference device
            </p>
            <h3>{health?.device?.toUpperCase() || 'Offline'}</h3>
          </div>

          <div className="stat">
            <ScanLine className="text-teal-700" />
            <p className="text-slate-500 text-sm mt-3">
              Inference time
            </p>
            <h3>
              {report
                ? `${report.inference_time_seconds.toFixed(2)} s`
                : '—'}
            </h3>
          </div>

        </div>

        <div className="grid lg:grid-cols-2 gap-6 mb-6">

          <Panel title="Upload colposcopy image">

            <input
              ref={inputRef}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              className="hidden"
              disabled={loading}
              onChange={e => selectFile(e.target.files[0])}
            />

            <div
              className={`upload-zone ${dragging ? 'dragging' : ''}`}
              onDragOver={e => {
                e.preventDefault()
                setDragging(true)
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={e => {
                e.preventDefault()
                setDragging(false)
                selectFile(e.dataTransfer.files[0])
              }}
            >

              <UploadCloud size={40} className="text-teal-700" />

              <p className="font-semibold mt-3">
                Drag and drop your image
              </p>

              <p className="text-sm text-slate-500 my-2">
                JPEG, PNG or WEBP · Maximum 10 MB
              </p>

              <button
                className="secondary"
                disabled={loading}
                onClick={() => inputRef.current?.click()}
              >
                Browse files
              </button>

            </div>

            {file && (
              <p className="text-sm mt-3 break-all text-slate-600">
                Selected: {file.name}
              </p>
            )}

            <label className="flex items-center gap-2 my-5 text-sm">
              <input
                type="checkbox"
                checked={gradcam}
                disabled={loading}
                onChange={e => setGradcam(e.target.checked)}
              />
              Generate Grad-CAM explanation
            </label>

            <div className="flex gap-3">
              <button
                className="primary flex-1"
                disabled={!file || loading || !ready}
                onClick={analyze}
              >
                {loading
                  ? <Loader2 className="animate-spin" size={18} />
                  : <Brain size={18} />}
                {loading ? 'Analyzing image...' : 'Analyze image'}
              </button>

              <button
                className="secondary"
                disabled={loading}
                onClick={reset}
              >
                Reset
              </button>
            </div>

            {error && (
              <div className="error mt-4">
                <AlertTriangle size={18} />
                <span>{error}</span>
              </div>
            )}

          </Panel>

          <Panel title="Image preview">

            {preview ? (
              <img
                src={preview}
                alt="Uploaded colposcopy image"
                className="medical-image"
              />
            ) : (
              <div className="placeholder">
                <ImageIcon size={40} />
                <p>No image selected</p>
              </div>
            )}

          </Panel>

        </div>

        {loading && (
          <div className="panel text-center mb-6">
            <Loader2
              className="animate-spin mx-auto text-teal-700"
              size={32}
            />
            <h3 className="font-semibold mt-3">
              Running AI models
            </h3>
            <p className="text-slate-500 text-sm mt-2">
              Generating classification and segmentation results.
            </p>
          </div>
        )}

        {result && (

          <div className="space-y-6">

            <div className="flex flex-wrap items-center justify-between gap-3">

              <h2 className="text-xl font-bold flex items-center gap-2">
                <CheckCircle2 className="text-teal-700" />
                Analysis results
              </h2>

              <button className="primary" onClick={downloadReport}>
                <Download size={18} />
                Download JSON report
              </button>

            </div>

            <div className="grid lg:grid-cols-2 gap-6">

              <Panel title="Transformation zone prediction">

                <p className="text-sm text-slate-500">
                  Weighted ensemble prediction
                </p>

                <div className="text-4xl font-bold text-teal-700 my-3">
                  {classification.predicted_class}
                </div>

                <p className="text-sm mb-5">
                  Model probability:
                  {' '}{percent(classification.model_probability)}
                </p>

                {Object.entries(classification.probabilities)
                  .map(([label, value]) => (
                    <ProbabilityBar
                      key={label}
                      label={label}
                      value={value}
                    />
                  ))}

                <p className="text-xs text-slate-500">
                  Probabilities are uncalibrated.
                  Transformation zone type is not cancer severity.
                </p>

              </Panel>

              <Panel title="Individual model predictions">

                <div className="overflow-x-auto">
                  <table>
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>Prediction</th>
                        <th>Probability</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(classification.individual_models)
                        .map(([name, prediction]) => (
                          <tr key={name}>
                            <td>{name.replaceAll('_', ' ')}</td>
                            <td>{prediction.predicted_class}</td>
                            <td>
                              {percent(prediction.model_probability)}
                            </td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>

                <p className="mt-5 text-sm">
                  Model agreement:
                  {' '}{classification.model_agreement} / 3
                </p>

              </Panel>

            </div>

            <Panel title="AI visualization results">

              <div className="grid md:grid-cols-3 gap-5">

                {[
                  ['segmentation_mask', 'U-Net predicted mask'],
                  ['segmentation_overlay', 'Segmentation overlay'],
                  ['gradcam_overlay', 'ResNet-50 Grad-CAM']
                ].map(([key, label]) => (

                  <div key={key}>

                    <h3 className="font-medium text-sm mb-3">
                      {label}
                    </h3>

                    {result.visualizations[key] ? (
                      <img
                        src={result.visualizations[key]}
                        alt={label}
                        className="medical-image"
                      />
                    ) : (
                      <div className="placeholder">
                        Not generated
                      </div>
                    )}

                  </div>
                ))}

              </div>

              <p className="text-sm text-slate-500 mt-4">
                Experimental outputs. Grad-CAM highlights model
                attention and does not establish lesion localization.
              </p>

            </Panel>

            <Panel title="Predicted annotation feature statistics">

              <div className="overflow-x-auto">

                <table>
                  <thead>
                    <tr>
                      <th>Feature</th>
                      <th>Predicted pixels</th>
                      <th>Image percentage</th>
                    </tr>
                  </thead>
                  <tbody>

                    {features.map(feature => (

                      <tr key={feature.class_id}>

                        <td>{feature.feature}</td>

                        <td>
                          {feature.predicted_mark_pixels.toLocaleString()}
                        </td>

                        <td>
                          {feature.predicted_mark_percentage.toFixed(4)}%
                        </td>

                      </tr>

                    ))}

                  </tbody>
                </table>

              </div>

              <p className="text-sm text-slate-500 mt-4">
                These values describe predicted annotation marks,
                not clinically measured lesion areas.
                Zero pixels does not establish absence of a feature.
              </p>

            </Panel>

            <Panel title="Model limitations">

              <ul className="list-disc pl-5 space-y-2 text-sm text-slate-600">

                {report.limitations.map((item, index) => (
                  <li key={index}>{item}</li>
                ))}

              </ul>

            </Panel>

          </div>

        )}

      </main>

      <footer className="text-center text-xs text-slate-500
        border-t border-slate-200 py-6 mt-8">

        CerviVision AI · Academic Research Prototype
        · Not for clinical diagnosis

      </footer>

    </div>
  )
}

export default App
