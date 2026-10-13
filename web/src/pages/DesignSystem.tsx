import { useState } from "react"
import { useTheme } from "@/components/theme-provider"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Input } from "@/components/ui/input"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Progress } from "@/components/ui/progress"
import { Skeleton } from "@/components/ui/skeleton"
import { 
  Heart, 
  Brain, 
  Upload, 
  Activity, 
  Cpu, 
  Settings, 
  Moon, 
  Sun, 
  AlertTriangle, 
  CheckCircle, 
  Info,
  Search,
  ScanHeart,
  BarChart3,
  Play
} from "lucide-react"

export default function App() {
  const { theme, setTheme } = useTheme()
  const [loading, setLoading] = useState(false)

  const simulateLoading = () => {
    setLoading(true)
    setTimeout(() => setLoading(false), 2000)
  }

  return (
    <div className="min-h-screen bg-background text-foreground pb-20 selection:bg-ai/30">
      {/* HEADER / NAVIGATION */}
      <header className="sticky top-0 z-40 w-full border-b bg-background/80 backdrop-blur-md">
        <div className="container flex h-16 items-center space-x-4 sm:justify-between sm:space-x-0">
          <div className="flex items-center gap-2 font-bold text-xl tracking-tight">
            <ScanHeart className="h-6 w-6 text-ai" />
            <span>FATEL RISK <span className="font-light opacity-70">V2</span></span>
          </div>
          <div className="flex flex-1 items-center justify-end space-x-4">
            <div className="flex items-center space-x-2">
              <Button 
                variant="ghost" 
                size="icon" 
                onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
              >
                <Sun className="h-[1.2rem] w-[1.2rem] rotate-0 scale-100 transition-all dark:-rotate-90 dark:scale-0" />
                <Moon className="absolute h-[1.2rem] w-[1.2rem] rotate-90 scale-0 transition-all dark:rotate-0 dark:scale-100" />
                <span className="sr-only">Toggle theme</span>
              </Button>
            </div>
          </div>
        </div>
      </header>

      <main className="container pt-8 md:pt-12">
        <div className="mb-12">
          <h1 className="text-4xl font-extrabold tracking-tight lg:text-5xl mb-4">
            Design System <span className="text-ai">& UI Kit</span>
          </h1>
          <p className="text-xl text-muted-foreground max-w-3xl">
            A premium AI research application interface for fetal ultrasound analysis. 
            This system prioritizes clarity, scientific precision, and a calm modern aesthetic.
          </p>
        </div>

        <Tabs defaultValue="typography" className="w-full">
          <TabsList className="mb-8 w-full justify-start overflow-x-auto rounded-none border-b bg-transparent p-0">
            <TabsTrigger value="typography" className="rounded-none border-b-2 border-transparent data-[state=active]:border-ai data-[state=active]:bg-transparent">Typography & Colors</TabsTrigger>
            <TabsTrigger value="components" className="rounded-none border-b-2 border-transparent data-[state=active]:border-ai data-[state=active]:bg-transparent">Components</TabsTrigger>
            <TabsTrigger value="cards" className="rounded-none border-b-2 border-transparent data-[state=active]:border-ai data-[state=active]:bg-transparent">Cards & States</TabsTrigger>
            <TabsTrigger value="imaging" className="rounded-none border-b-2 border-transparent data-[state=active]:border-ai data-[state=active]:bg-transparent">Medical Imaging</TabsTrigger>
          </TabsList>
          
          <TabsContent value="typography" className="space-y-12 animate-in fade-in slide-in-from-bottom-4 duration-500">
            
            {/* TYPOGRAPHY SECTION */}
            <section>
              <h2 className="text-2xl font-semibold tracking-tight mb-6 border-b pb-2 flex items-center gap-2">
                <span className="bg-primary/10 text-primary p-1.5 rounded-md"><Settings className="w-5 h-5"/></span>
                Typography Hierarchy
              </h2>
              <div className="space-y-8 max-w-3xl">
                <div>
                  <div className="text-sm text-muted-foreground mb-1 font-mono">Display Heading</div>
                  <h1 className="text-5xl font-extrabold tracking-tight lg:text-6xl">Research Platform</h1>
                </div>
                <div>
                  <div className="text-sm text-muted-foreground mb-1 font-mono">Heading 1 (H1)</div>
                  <h1 className="text-4xl font-bold tracking-tight">Fetal Heart Analysis</h1>
                </div>
                <div>
                  <div className="text-sm text-muted-foreground mb-1 font-mono">Heading 2 (H2)</div>
                  <h2 className="text-3xl font-semibold tracking-tight">Model Confidence</h2>
                </div>
                <div>
                  <div className="text-sm text-muted-foreground mb-1 font-mono">Heading 3 (H3)</div>
                  <h3 className="text-2xl font-semibold tracking-tight">Segmentation Metrics</h3>
                </div>
                <div>
                  <div className="text-sm text-muted-foreground mb-1 font-mono">Body text</div>
                  <p className="leading-7 [&:not(:first-child)]:mt-6">
                    The analysis utilizes a temporal convolution network to establish frame-by-frame 
                    probabilities. The segmentation overlay highlights regions of interest associated 
                    with four-chamber views.
                  </p>
                </div>
                <div>
                  <div className="text-sm text-muted-foreground mb-1 font-mono">Metric / Stat</div>
                  <div className="text-4xl font-mono font-medium tracking-tighter">98.4%</div>
                </div>
              </div>
            </section>

            {/* COLOR SYSTEM */}
            <section>
              <h2 className="text-2xl font-semibold tracking-tight mb-6 border-b pb-2 flex items-center gap-2">
                <span className="bg-primary/10 text-primary p-1.5 rounded-md"><Settings className="w-5 h-5"/></span>
                Semantic Colors
              </h2>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                <div className="space-y-2">
                  <div className="h-24 rounded-lg bg-background border shadow-sm"></div>
                  <div className="text-sm font-medium">Background</div>
                  <div className="text-xs text-muted-foreground">App surface</div>
                </div>
                <div className="space-y-2">
                  <div className="h-24 rounded-lg bg-card border shadow-sm"></div>
                  <div className="text-sm font-medium">Card</div>
                  <div className="text-xs text-muted-foreground">Elevated surface</div>
                </div>
                <div className="space-y-2">
                  <div className="h-24 rounded-lg bg-primary flex items-center justify-center shadow-sm">
                    <span className="text-primary-foreground text-sm font-medium">Primary</span>
                  </div>
                  <div className="text-sm font-medium">Primary Action</div>
                  <div className="text-xs text-muted-foreground">Cool Blue</div>
                </div>
                <div className="space-y-2">
                  <div className="h-24 rounded-lg bg-ai flex items-center justify-center shadow-sm">
                    <span className="text-ai-foreground text-sm font-medium">AI Accent</span>
                  </div>
                  <div className="text-sm font-medium">Secondary AI</div>
                  <div className="text-xs text-muted-foreground">Cyan/Teal Accent</div>
                </div>
              </div>

              <h3 className="text-lg font-medium mt-8 mb-4">Medical States</h3>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                <div className="space-y-2">
                  <div className="h-24 rounded-lg bg-status-normal flex items-center justify-center shadow-sm">
                    <span className="text-white text-sm font-medium flex items-center gap-1"><CheckCircle className="w-4 h-4"/> Normal</span>
                  </div>
                </div>
                <div className="space-y-2">
                  <div className="h-24 rounded-lg bg-status-abnormal flex items-center justify-center shadow-sm">
                    <span className="text-white text-sm font-medium flex items-center gap-1"><AlertTriangle className="w-4 h-4"/> Abnormal</span>
                  </div>
                </div>
                <div className="space-y-2">
                  <div className="h-24 rounded-lg bg-status-uncertain flex items-center justify-center shadow-sm">
                    <span className="text-black text-sm font-medium flex items-center gap-1"><Info className="w-4 h-4"/> Uncertain</span>
                  </div>
                </div>
                <div className="space-y-2">
                  <div className="h-24 rounded-lg bg-status-invalid flex items-center justify-center shadow-sm">
                    <span className="text-white text-sm font-medium">Invalid</span>
                  </div>
                </div>
              </div>
            </section>
          </TabsContent>

          <TabsContent value="components" className="space-y-12 animate-in fade-in slide-in-from-bottom-4 duration-500">
            {/* BUTTONS */}
            <section>
              <h2 className="text-2xl font-semibold tracking-tight mb-6 border-b pb-2 flex items-center gap-2">
                <span className="bg-primary/10 text-primary p-1.5 rounded-md"><Play className="w-5 h-5"/></span>
                Buttons & Inputs
              </h2>
              <div className="flex flex-wrap gap-4 mb-8 items-end">
                <Button>Run AI Analysis</Button>
                <Button variant="secondary">View Results</Button>
                <Button variant="outline">Select Model</Button>
                <Button variant="ghost">Cancel</Button>
                <Button variant="destructive">Delete Scan</Button>
                <Button className="bg-ai text-ai-foreground hover:bg-ai/90">
                  <Cpu className="w-4 h-4 mr-2" /> Start Processing
                </Button>
                <Button onClick={simulateLoading} disabled={loading}>
                  {loading ? "Processing..." : "Simulate Loading"}
                </Button>
              </div>

              <div className="grid md:grid-cols-2 gap-8 max-w-2xl">
                <div className="space-y-4">
                  <h3 className="text-sm font-medium text-muted-foreground">Text Inputs</h3>
                  <div className="flex items-center gap-2">
                    <Search className="w-4 h-4 text-muted-foreground absolute ml-3" />
                    <Input placeholder="Search patient ID or scan..." className="pl-9" />
                  </div>
                  <Input type="file" />
                </div>
              </div>
            </section>

            {/* BADGES */}
            <section>
              <h2 className="text-2xl font-semibold tracking-tight mb-6 border-b pb-2 flex items-center gap-2">
                <span className="bg-primary/10 text-primary p-1.5 rounded-md"><Activity className="w-5 h-5"/></span>
                Badges & Tags
              </h2>
              <div className="flex flex-wrap gap-4">
                <Badge>Standard Badge</Badge>
                <Badge variant="secondary">Processing</Badge>
                <Badge variant="outline">v2.1.0-model</Badge>
                <Badge variant="normal">Normal</Badge>
                <Badge variant="abnormal">CHD</Badge>
                <Badge variant="uncertain">Uncertain</Badge>
                <Badge variant="invalid">Invalid Segmentation</Badge>
                <Badge variant="ai">AI Verified</Badge>
              </div>
            </section>

            {/* ALERTS */}
            <section>
              <h2 className="text-2xl font-semibold tracking-tight mb-6 border-b pb-2 flex items-center gap-2">
                <span className="bg-primary/10 text-primary p-1.5 rounded-md"><AlertTriangle className="w-5 h-5"/></span>
                Alerts & Banners
              </h2>
              <div className="space-y-4 max-w-2xl">
                <Alert>
                  <Info className="h-4 w-4" />
                  <AlertTitle>Analysis Complete</AlertTitle>
                  <AlertDescription>
                    The AI analysis has finished processing 124 frames. View the results panel for confidence metrics.
                  </AlertDescription>
                </Alert>
                <Alert variant="destructive">
                  <AlertTriangle className="h-4 w-4" />
                  <AlertTitle>Quality Warning</AlertTitle>
                  <AlertDescription>
                    The uploaded ultrasound video has significant noise or artifacts. Model predictions may be degraded.
                  </AlertDescription>
                </Alert>
              </div>
            </section>
          </TabsContent>

          <TabsContent value="cards" className="space-y-12 animate-in fade-in slide-in-from-bottom-4 duration-500">
            <section>
              <h2 className="text-2xl font-semibold tracking-tight mb-6 border-b pb-2">Cards & Panels</h2>
              
              <div className="grid md:grid-cols-3 gap-6">
                {/* Stat Card */}
                <Card className="shadow-sm hover:shadow-md transition-all duration-300">
                  <CardHeader className="pb-2">
                    <CardTitle className="text-sm font-medium text-muted-foreground flex items-center justify-between">
                      Model Confidence
                      <BarChart3 className="w-4 h-4 text-ai" />
                    </CardTitle>
                  </CardHeader>
                  <CardContent>
                    <div className="text-4xl font-mono tracking-tighter">94.2<span className="text-lg text-muted-foreground">%</span></div>
                    <Progress value={94.2} className="h-1 mt-4" />
                  </CardContent>
                </Card>

                {/* Status Card */}
                <Card className="shadow-sm border-l-4 border-l-status-abnormal">
                  <CardHeader className="pb-2">
                    <CardTitle className="text-sm font-medium text-muted-foreground">
                      Analysis Output
                    </CardTitle>
                  </CardHeader>
                  <CardContent>
                    <div className="text-xl font-bold flex items-center gap-2">
                      <Heart className="w-5 h-5 text-status-abnormal fill-status-abnormal/20" />
                      Suspected CHD
                    </div>
                    <p className="text-xs text-muted-foreground mt-2">
                      High probability detected in 4-chamber view sequence.
                    </p>
                  </CardContent>
                </Card>

                {/* Upload Card */}
                <Card className="shadow-sm border-dashed">
                  <CardHeader className="pb-2">
                    <CardTitle className="text-sm font-medium text-muted-foreground flex items-center gap-2">
                      <Upload className="w-4 h-4" /> New Analysis
                    </CardTitle>
                  </CardHeader>
                  <CardContent className="flex flex-col items-center justify-center pt-6 pb-2">
                    <Button variant="outline" className="w-full h-12 border-dashed bg-secondary/50">
                      Select Video File
                    </Button>
                  </CardContent>
                </Card>
              </div>
            </section>

            <section>
              <h2 className="text-2xl font-semibold tracking-tight mb-6 border-b pb-2">Data Processing States</h2>
              <div className="grid md:grid-cols-2 gap-6">
                <Card>
                  <CardHeader>
                    <CardTitle>Processing Scan_77492.mp4</CardTitle>
                    <CardDescription>Segmenting structures and calculating temporal dependencies.</CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-4">
                    <div className="space-y-1.5">
                      <div className="flex justify-between text-sm">
                        <span className="text-muted-foreground">Frame extraction</span>
                        <span className="font-mono">100%</span>
                      </div>
                      <Progress value={100} className="h-1" />
                    </div>
                    <div className="space-y-1.5">
                      <div className="flex justify-between text-sm">
                        <span className="text-muted-foreground">Spatial Analysis</span>
                        <span className="font-mono">45%</span>
                      </div>
                      <Progress value={45} className="h-1 [&>div]:bg-ai" />
                    </div>
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader>
                    <CardTitle>Loading Results</CardTitle>
                    <CardDescription>Fetching model explanation maps.</CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-4">
                    <Skeleton className="h-4 w-full" />
                    <Skeleton className="h-4 w-3/4" />
                    <div className="grid grid-cols-3 gap-2 mt-4">
                      <Skeleton className="h-20 w-full" />
                      <Skeleton className="h-20 w-full" />
                      <Skeleton className="h-20 w-full" />
                    </div>
                  </CardContent>
                </Card>
              </div>
            </section>
          </TabsContent>

          <TabsContent value="imaging" className="space-y-12 animate-in fade-in slide-in-from-bottom-4 duration-500">
            <section>
              <h2 className="text-2xl font-semibold tracking-tight mb-6 border-b pb-2">Medical Imaging Visual Language</h2>
              <p className="text-muted-foreground mb-6 max-w-3xl">
                The visual framework for ultrasound imaging emphasizes the content. Controls are muted, 
                and overlays use precise, high-contrast scientific colors for clarity without being overwhelming.
              </p>

              <div className="grid lg:grid-cols-2 gap-8">
                {/* Mock Image Viewer */}
                <Card className="overflow-hidden shadow-md">
                  <div className="aspect-video bg-black/90 relative group">
                    {/* Mock Ultrasound Content */}
                    <div className="absolute inset-0 flex items-center justify-center">
                      <div className="w-48 h-48 rounded-full border-2 border-white/10 flex items-center justify-center opacity-50 bg-gradient-to-br from-white/5 to-transparent blur-sm"></div>
                      <div className="absolute w-24 h-16 border border-ai/50 rounded flex items-center justify-center">
                        <div className="w-2 h-2 bg-ai rounded-full animate-ping"></div>
                      </div>
                    </div>
                    
                    {/* Overlays */}
                    <div className="absolute top-4 left-4 flex gap-2">
                      <Badge variant="secondary" className="bg-black/50 text-white backdrop-blur-md border-white/10">Fetal Heart</Badge>
                      <Badge variant="outline" className="bg-black/50 text-white backdrop-blur-md border-white/10 font-mono">FR: 34</Badge>
                    </div>
                    
                    <div className="absolute top-4 right-4 text-xs font-mono text-white/50 text-right">
                      MI: 0.9<br/>
                      TIS: 0.2
                    </div>

                    {/* Viewer Controls (Visible on hover) */}
                    <div className="absolute bottom-0 inset-x-0 p-4 bg-gradient-to-t from-black/80 to-transparent opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-between">
                      <div className="flex gap-2">
                        <Button size="icon" variant="secondary" className="h-8 w-8 bg-white/10 hover:bg-white/20 text-white border-0"><Play className="w-4 h-4" /></Button>
                        <Button size="icon" variant="secondary" className="h-8 w-8 bg-white/10 hover:bg-white/20 text-white border-0"><Settings className="w-4 h-4" /></Button>
                      </div>
                      <div className="text-xs font-mono text-white/70">
                        Frame 124 / 350
                      </div>
                    </div>
                  </div>
                  <CardContent className="p-4 flex justify-between items-center bg-card">
                    <div>
                      <h4 className="font-semibold text-sm">Apical 4-Chamber View</h4>
                      <p className="text-xs text-muted-foreground">High confidence detection</p>
                    </div>
                    <Badge variant="abnormal">Abnormal Detected</Badge>
                  </CardContent>
                </Card>

                <div className="space-y-6">
                  <h3 className="font-semibold flex items-center gap-2">
                    <Brain className="w-4 h-4 text-ai"/> Analysis Breakdown
                  </h3>
                  
                  <div className="space-y-4">
                    <div className="flex items-center gap-4">
                      <div className="w-2 h-12 bg-status-abnormal rounded-full"></div>
                      <div className="flex-1">
                        <div className="flex justify-between items-end mb-1">
                          <span className="text-sm font-medium">Ventricular Septal Defect Probability</span>
                          <span className="font-mono text-sm text-status-abnormal font-bold">87%</span>
                        </div>
                        <Progress value={87} className="h-1.5 [&>div]:bg-status-abnormal" />
                      </div>
                    </div>
                    
                    <div className="flex items-center gap-4">
                      <div className="w-2 h-12 bg-status-normal rounded-full"></div>
                      <div className="flex-1">
                        <div className="flex justify-between items-end mb-1">
                          <span className="text-sm font-medium">Atrial Structure</span>
                          <span className="font-mono text-sm text-status-normal font-bold">12%</span>
                        </div>
                        <Progress value={12} className="h-1.5 [&>div]:bg-status-normal" />
                      </div>
                    </div>
                    
                    <div className="flex items-center gap-4 opacity-50">
                      <div className="w-2 h-12 bg-status-invalid rounded-full"></div>
                      <div className="flex-1">
                        <div className="flex justify-between items-end mb-1">
                          <span className="text-sm font-medium">Outflow Tracts</span>
                          <span className="font-mono text-sm">N/A</span>
                        </div>
                        <Progress value={0} className="h-1.5 bg-muted" />
                        <p className="text-xs text-muted-foreground mt-1">Not visible in current view</p>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </section>
          </TabsContent>
        </Tabs>
      </main>
    </div>
  )
}
