import { useLocation, Link, useNavigate } from "react-router-dom"
import { useTheme } from "@/components/theme-provider"
import { Button } from "@/components/ui/button"
import { Moon, Sun, Menu, X, Activity, Plus } from "lucide-react"
import { useState } from "react"
import { navigation } from "./Sidebar"
import { cn } from "@/lib/utils"

export function TopBar() {
  const location = useLocation()
  const { theme, setTheme } = useTheme()
  const navigate = useNavigate()
  const [mobileOpen, setMobileOpen] = useState(false)

  const pageNames: Record<string, string> = {
    "/": "FetalSense AI",
    "/dashboard": "FetalSense AI",
    "/analysis": "New Analysis",
    "/guide": "Learn",
    "/about": "About",
    "/settings": "Settings",
  }

  let title = "FetalSense AI"
  if (location.pathname.startsWith("/results")) {
    title = "Analysis Results"
  } else {
    title = pageNames[location.pathname] || title
  }

  return (
    <>
      <header className="h-16 border-b border-border bg-background/95 backdrop-blur-sm flex items-center justify-between px-6 z-20 sticky top-0 shrink-0">
        {/* Mobile brand + hamburger */}
        <div className="flex items-center gap-3 md:hidden">
          <button
            onClick={() => setMobileOpen(true)}
            className="w-9 h-9 flex items-center justify-center rounded-lg text-muted-foreground hover:text-foreground hover:bg-secondary transition-colors cursor-pointer"
            aria-label="Open navigation"
          >
            <Menu className="h-4.5 w-4.5" />
          </button>
          <Link to="/" className="flex items-center gap-2.5">
            <div className="w-7 h-7 rounded-lg bg-foreground text-background flex items-center justify-center shadow-xs">
              <Activity className="w-4 h-4 stroke-[2]" />
            </div>
            <span className="font-bold text-[15px] text-foreground">FetalSense AI</span>
          </Link>
        </div>

        {/* Desktop: page title */}
        <div className="hidden md:flex items-center">
          <h1 className="text-sm font-medium text-muted-foreground">{title}</h1>
        </div>

        {/* Right actions */}
        <div className="flex items-center gap-1.5">
          {/* Quick new analysis action on results page */}
          {location.pathname.startsWith("/results") && (
            <Button
              size="sm"
              onClick={() => navigate("/analysis")}
              className="h-8 px-3 text-xs font-medium gap-1.5 rounded-md mr-1 cursor-pointer"
            >
              <Plus className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">New Analysis</span>
            </Button>
          )}

          <Button
            variant="ghost"
            size="icon"
            onClick={() => setTheme(theme === "light" ? "dark" : "light")}
            className="w-8 h-8 text-muted-foreground hover:text-foreground rounded-md cursor-pointer transition-colors"
          >
            {theme === "light" ? <Moon className="h-4 w-4" /> : <Sun className="h-4 w-4" />}
            <span className="sr-only">Toggle theme</span>
          </Button>
        </div>
      </header>

      {/* Mobile navigation overlay */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 md:hidden">
          <div className="absolute inset-0 bg-black/40" onClick={() => setMobileOpen(false)} />
          <div className="absolute left-0 top-0 h-full w-64 bg-background border-r border-border flex flex-col">
            <div className="flex h-14 items-center justify-between px-4 border-b border-border">
              <Link to="/" onClick={() => setMobileOpen(false)} className="flex items-center gap-2">
                <div className="w-6 h-6 rounded-md bg-foreground text-background flex items-center justify-center">
                  <Activity className="w-3.5 h-3.5" />
                </div>
                <span className="font-semibold text-sm">FetalSense AI</span>
              </Link>
              <button
                onClick={() => setMobileOpen(false)}
                className="w-7 h-7 flex items-center justify-center rounded-md text-muted-foreground hover:text-foreground hover:bg-secondary"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <nav className="flex-1 p-3 space-y-0.5">
              {navigation.map((item) => {
                const isActive = location.pathname === item.href ||
                  (location.pathname.startsWith(item.href) && item.href !== "/dashboard" && item.href !== "/")
                return (
                  <Link
                    key={item.name}
                    to={item.href}
                    onClick={() => setMobileOpen(false)}
                    className={cn(
                      "flex items-center gap-2.5 rounded-md px-3 py-2.5 text-sm font-medium transition-colors",
                      isActive
                        ? "bg-secondary text-foreground"
                        : "text-muted-foreground hover:text-foreground hover:bg-secondary/60"
                    )}
                  >
                    <item.icon className="h-4 w-4 shrink-0" strokeWidth={isActive ? 2 : 1.5} />
                    {item.name}
                  </Link>
                )
              })}
            </nav>
          </div>
        </div>
      )}
    </>
  )
}
