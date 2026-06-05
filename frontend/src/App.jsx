import { useEffect, useMemo, useState } from 'react'
import { Bar } from 'react-chartjs-2'
import {
  BarElement,
  CategoryScale,
  Chart as ChartJS,
  Legend,
  LinearScale,
  Tooltip,
} from 'chart.js'
import './App.css'

ChartJS.register(CategoryScale, LinearScale, BarElement, Tooltip, Legend)

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'
const ALLOWED_FILE_TYPES = new Set(['image/png', 'image/jpeg'])

function isSafePreviewUrl(url) {
  try {
    return new URL(url).protocol === 'blob:'
  } catch {
    return false
  }
}

function App() {
  const [files, setFiles] = useState([])
  const [predictions, setPredictions] = useState([])
  const [history, setHistory] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const previews = useMemo(() => {
    return files
      .map((file) => ({ file, url: URL.createObjectURL(file) }))
      .map(({ file, url }) => ({ file, url: isSafePreviewUrl(url) ? url : '' }))
      .filter(({ url }) => url)
  }, [files])

  useEffect(() => {
    void loadHistory()
  }, [])

  useEffect(() => {
    return () => {
      previews.forEach(({ url }) => URL.revokeObjectURL(url))
    }
  }, [previews])

  async function loadHistory() {
    try {
        const response = await fetch(`${API_BASE_URL}/history?limit=20`)
        if (!response.ok) {
          throw new Error('history request failed')
        }
        setHistory(await response.json())
      } catch {
        setHistory([])
      }
  }

  function normalizeFiles(fileList) {
    const selected = Array.from(fileList ?? [])
    const valid = selected.filter((file) => ALLOWED_FILE_TYPES.has(file.type))

    if (valid.length !== selected.length) {
      setError('Only JPG and PNG images are supported.')
    } else {
      setError('')
    }

    setFiles(valid)
  }

  function onFileChange(event) {
    normalizeFiles(event.target.files)
  }

  function onDrop(event) {
    event.preventDefault()
    normalizeFiles(event.dataTransfer.files)
  }

  function onDragOver(event) {
    event.preventDefault()
  }

  async function submitFiles() {
    if (!files.length) {
      setError('Please select at least one image.')
      return
    }

    setLoading(true)
    setError('')

    try {
      if (files.length === 1) {
        const formData = new FormData()
        formData.append('image', files[0])
        const response = await fetch(`${API_BASE_URL}/predict`, { method: 'POST', body: formData })
        if (!response.ok) {
          throw await response.json()
        }
        setPredictions([await response.json()])
      } else {
        const formData = new FormData()
        files.forEach((file) => formData.append('images', file))
        const response = await fetch(`${API_BASE_URL}/predict/batch`, { method: 'POST', body: formData })
        if (!response.ok) {
          throw await response.json()
        }
        const payload = await response.json()
        setPredictions(payload.predictions)
      }
      await loadHistory()
    } catch (requestError) {
      const detail = requestError?.detail
      setError(detail || 'Prediction failed. Verify backend is running.')
    } finally {
      setLoading(false)
    }
  }

  const trendData = useMemo(() => {
    const counts = history.reduce((acc, row) => {
      acc[row.disease] = (acc[row.disease] || 0) + 1
      return acc
    }, {})

    return {
      labels: Object.keys(counts),
      datasets: [
        {
          label: 'Detections',
          data: Object.values(counts),
          backgroundColor: '#2c7a7b',
        },
      ],
    }
  }, [history])

  return (
    <main className="container">
      <header>
        <h1>Crop Disease Detection</h1>
        <p>Upload crop images for instant disease diagnosis and treatment guidance.</p>
      </header>

      <section className="card">
        <div className="dropzone" onDragOver={onDragOver} onDrop={onDrop}>
          <p>Drag & drop JPG/PNG images here or choose files.</p>
          <input type="file" accept="image/png,image/jpeg" multiple onChange={onFileChange} />
        </div>

        {!!previews.length && (
          <div className="preview-grid">
            {previews.map(({ file }) => (
              <article key={`${file.name}-${file.lastModified}`}>
                <small>{file.name}</small>
                <small>{(file.size / 1024).toFixed(1)} KB</small>
                <small>{file.type}</small>
              </article>
            ))}
          </div>
        )}

        <button disabled={loading} onClick={submitFiles} type="button">
          {loading ? 'Detecting...' : `Run Detection${files.length > 1 ? ` (${files.length})` : ''}`}
        </button>
        {!!error && <p className="error">{error}</p>}
      </section>

      {!!predictions.length && (
        <section className="card">
          <h2>Latest Results</h2>
          <div className="result-grid">
            {predictions.map((item) => (
              <article key={item.filename} className="result-card">
                <h3>{item.filename}</h3>
                <p>
                  <strong>Disease:</strong> {item.detection.disease}
                </p>
                <p>
                  <strong>Crop:</strong> {item.detection.crop_type}
                </p>
                <p>
                  <strong>Confidence:</strong> {(item.detection.confidence * 100).toFixed(1)}%
                </p>
                <p>
                  <strong>Severity:</strong>{' '}
                  <span className={`severity ${item.detection.severity.toLowerCase()}`}>
                    {item.detection.severity}
                  </span>
                </p>
                <p>
                  <strong>Recommendation:</strong> {item.detection.recommendation}
                </p>
              </article>
            ))}
          </div>
        </section>
      )}

      <section className="card">
        <h2>Disease Trend Analytics</h2>
        {trendData.labels.length ? <Bar data={trendData} /> : <p>No detections yet.</p>}
      </section>

      <section className="card">
        <h2>Detection History</h2>
        <div className="history">
          {history.length ? (
            history.map((item) => (
              <article key={item.id} className="history-item">
                <div>
                  <strong>{item.filename}</strong>
                  <p>
                    {item.crop_type} • {item.disease} • {(item.confidence * 100).toFixed(1)}%
                  </p>
                </div>
                <small>{new Date(item.timestamp).toLocaleString()}</small>
              </article>
            ))
          ) : (
            <p>No history available.</p>
          )}
        </div>
      </section>
    </main>
  )
}

export default App
