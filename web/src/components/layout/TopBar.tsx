import { useLocation } from "react-router-dom"
import { useTheme } from "@/components/theme-provider"
import { Button } from "@/components/ui/button"
import { Moon, Sun, User } from "lucide-react"

export function TopBar() {
  const location = useLocation()
  const { theme, setTheme } = useTheme()

  const pageNames: Record<string, string> = {
    '/dashboard': 'Dashboard',
    '/analysis': 'New Analysis',
    '/history': 'History',
    '/about': 'About',
    '/settings': 'Settings',
  }

  // Handle dynamic routes like /results/:id
  let title = "FetalSense AI"
  if (location.pathname.startsWith('/results')) {
    title = 'Analysis Results'
  } else {
    title = pageNames[location.pathname] || title
  }

  return (
    <header className="h-16 border-b border-border bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/60 flex items-center justify-between px-6 z-20 sticky top-0">
      <div className="flex items-center gap-4">
        <h1 className="text-lg font-semibold tracking-tight">{title}</h1>
      </div>
      
      <div className="flex items-center gap-4">
        <Button
          variant="ghost"
          size="icon"
          onClick={() => setTheme(theme === "light" ? "dark" : "light")}
          className="text-muted-foreground hover:text-foreground rounded-full"
        >
          {theme === "light" ? <Moon className="h-4 w-4" /> : <Sun className="h-4 w-4" />}
          <span className="sr-only">Toggle theme</span>
        </Button>
        
        <Button variant="ghost" size="icon" className="rounded-full bg-secondary text-secondary-foreground hover:bg-secondary/80">
          <User className="h-4 w-4" />
        </Button>
      </div>
    </header>
  )
}
