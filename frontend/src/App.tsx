import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { AppProvider } from './contexts/AppContext'
import Layout from './components/Layout'
import Dashboard from './pages/Dashboard'
import Detection from './pages/Detection'
import Federated from './pages/Federated'
import Monitoring from './pages/Monitoring'
import Experiments from './pages/Experiments'
import About from './pages/About'
import Architecture from './pages/Architecture'
import Clients from './pages/Clients'
import Datasets from './pages/Datasets'
import Runs from './pages/Runs'
import Models from './pages/Models'
import './App.css'

function AppRoutes() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<Dashboard />} />
        <Route path="/detection" element={<Detection />} />
        <Route path="/federated" element={<Federated />} />
        <Route path="/monitoring" element={<Monitoring />} />
        <Route path="/experiments" element={<Experiments />} />
        <Route path="/about" element={<About />} />
        <Route path="/architecture" element={<Architecture />} />
        <Route path="/clients" element={<Clients />} />
        <Route path="/datasets" element={<Datasets />} />
        <Route path="/runs" element={<Runs />} />
        <Route path="/models" element={<Models />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Layout>
  )
}

export default function App() {
  return (
    <AppProvider>
      <BrowserRouter>
        <AppRoutes />
      </BrowserRouter>
    </AppProvider>
  )
}
