import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom"
import { ThemeProvider } from "./components/theme-provider"
import { SettingsProvider, useSettings } from "./context/settings-context"
import { MotionConfig } from "framer-motion"
import { AppShell } from "./components/layout/AppShell"
import { Dashboard } from "./pages/Dashboard"
import { Analysis } from "./pages/Analysis"
import { Results } from "./pages/Results"
import { Guide } from "./pages/Guide"
import { About } from "./pages/About"
import { Settings } from "./pages/Settings"

import { Toaster } from "@/components/ui/sonner"

function MotionWrapper({ children }: { children: React.ReactNode }) {
  const { settings } = useSettings()
  const isReduced = settings.reduceAnimations || settings.reduceMotion

  return (
    <MotionConfig reducedMotion={isReduced ? "always" : "user"}>
      {children}
    </MotionConfig>
  )
}

export default function App() {
  return (
    <ThemeProvider defaultTheme="light" storageKey="vite-ui-theme">
      <SettingsProvider>
        <MotionWrapper>
          <BrowserRouter>
            <Routes>
              <Route path="/" element={<AppShell />}>
                <Route index element={<Navigate to="/dashboard" replace />} />
                <Route path="dashboard" element={<Dashboard />} />
                <Route path="analysis" element={<Analysis />} />
                <Route path="results" element={<Results />} />
                <Route path="results/:analysisId" element={<Results />} />
                <Route path="guide" element={<Guide />} />
                <Route path="about" element={<About />} />
                <Route path="settings" element={<Settings />} />
              </Route>
            </Routes>
          </BrowserRouter>
          <Toaster />
        </MotionWrapper>
      </SettingsProvider>
    </ThemeProvider>
  )
}

