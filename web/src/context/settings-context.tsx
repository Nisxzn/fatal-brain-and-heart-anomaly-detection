import React, { createContext, useContext, useEffect, useState } from "react"
import { useTheme } from "@/components/theme-provider"

export type ThemeSetting = "light" | "dark" | "system"
export type DensitySetting = "comfortable" | "compact"
export type AnalysisModeSetting = "auto" | "heart" | "brain"
export type ResultViewSetting = "summary" | "detailed"

export interface AppSettings {
  // Appearance
  theme: ThemeSetting
  density: DensitySetting
  reduceAnimations: boolean

  // Analysis Preferences
  defaultAnalysisMode: AnalysisModeSetting
  autoStartAnalysis: boolean

  // Results Preferences
  defaultResultView: ResultViewSetting
  showAiHighlightsAutomatically: boolean
  showProbabilityDistribution: boolean

  // Accessibility
  largerText: boolean
  highContrast: boolean
  reduceMotion: boolean
}

export const DEFAULT_SETTINGS: AppSettings = {
  theme: "light",
  density: "comfortable",
  reduceAnimations: false,
  defaultAnalysisMode: "auto",
  autoStartAnalysis: false,
  defaultResultView: "detailed",
  showAiHighlightsAutomatically: false,
  showProbabilityDistribution: true,
  largerText: false,
  highContrast: false,
  reduceMotion: false,
}

const SETTINGS_STORAGE_KEY = "fetalsense_app_settings"

interface SettingsContextType {
  settings: AppSettings
  updateSetting: <K extends keyof AppSettings>(key: K, value: AppSettings[K]) => void
  resetSettings: () => void
  clearTemporaryData: () => void
}

const SettingsContext = createContext<SettingsContextType | undefined>(undefined)

export function SettingsProvider({ children }: { children: React.ReactNode }) {
  const { theme: activeTheme, setTheme: setActiveTheme } = useTheme()

  const [settings, setSettings] = useState<AppSettings>(() => {
    try {
      const stored = localStorage.getItem(SETTINGS_STORAGE_KEY)
      if (stored) {
        const parsed = JSON.parse(stored)
        return {
          ...DEFAULT_SETTINGS,
          ...parsed,
          theme: (parsed.theme || activeTheme || DEFAULT_SETTINGS.theme) as ThemeSetting,
        }
      }
    } catch (e) {
      console.warn("Failed to parse stored settings", e)
    }
    return {
      ...DEFAULT_SETTINGS,
      theme: (activeTheme as ThemeSetting) || DEFAULT_SETTINGS.theme,
    }
  })

  // Synchronize DOM classes whenever settings change
  useEffect(() => {
    const root = document.documentElement

    // Density
    root.classList.toggle("density-compact", settings.density === "compact")
    root.setAttribute("data-density", settings.density)

    // Motion / Animation reduction
    const isMotionReduced = settings.reduceAnimations || settings.reduceMotion
    root.classList.toggle("reduce-motion", isMotionReduced)

    // Larger text
    root.classList.toggle("larger-text", settings.largerText)

    // High contrast
    root.classList.toggle("high-contrast", settings.highContrast)

    // Save to localStorage
    try {
      localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(settings))
    } catch (e) {
      console.warn("Failed to persist settings", e)
    }
  }, [settings])

  // Sync theme changes with ThemeProvider
  const updateSetting = <K extends keyof AppSettings>(key: K, value: AppSettings[K]) => {
    if (key === "theme") {
      setActiveTheme(value as ThemeSetting)
    }
    setSettings(prev => ({
      ...prev,
      [key]: value,
    }))
  }

  const resetSettings = () => {
    setActiveTheme(DEFAULT_SETTINGS.theme)
    setSettings(DEFAULT_SETTINGS)
    try {
      localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(DEFAULT_SETTINGS))
    } catch (e) {
      console.warn("Failed to reset settings", e)
    }
  }

  const clearTemporaryData = () => {
    try {
      // Clear session storage
      sessionStorage.clear()
      
      // Clear non-essential localStorage items
      const protectedKeys = [SETTINGS_STORAGE_KEY, "vite-ui-theme"]
      for (let i = localStorage.length - 1; i >= 0; i--) {
        const key = localStorage.key(i)
        if (key && !protectedKeys.includes(key)) {
          localStorage.removeItem(key)
        }
      }
    } catch (e) {
      console.warn("Error clearing temporary data", e)
    }
  }

  return (
    <SettingsContext.Provider
      value={{
        settings,
        updateSetting,
        resetSettings,
        clearTemporaryData,
      }}
    >
      {children}
    </SettingsContext.Provider>
  )
}

export function useSettings() {
  const context = useContext(SettingsContext)
  if (!context) {
    throw new Error("useSettings must be used within a SettingsProvider")
  }
  return context
}
