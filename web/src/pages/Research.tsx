import { PageHeader } from "@/components/layout/PageHeader"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { RESEARCH_OVERVIEW } from "@/data/research"
import { DATASETS } from "@/data/datasets"
import { EVALUATION_METRICS } from "@/data/metrics"

import { DatasetCard } from "@/components/research/DatasetCard"
import { MetricCard } from "@/components/research/MetricCard"
import { ArchitectureDiagram } from "@/components/research/ArchitectureDiagram"
import { MethodologyTimeline } from "@/components/research/MethodologyTimeline"
import { LimitationCard } from "@/components/research/LimitationCard"
import { ReferenceList } from "@/components/research/ReferenceList"
import { ResearchDisclaimer } from "@/components/research/ResearchDisclaimer"

import { Card, CardContent } from "@/components/ui/card"
import { Cpu, Box, Camera, Settings2, BarChart2 } from "lucide-react"

export function Research() {
  return (
    <div className="animate-in fade-in slide-in-from-bottom-4 duration-500 max-w-7xl mx-auto px-6 py-8">
      <PageHeader 
        category="Documentation"
        title="Research Center" 
        description="Explore the datasets, models, experimental design, and evaluation behind FATEL RISK V2."
        breadcrumbs={[
          { label: "Research", href: "/research" }
        ]}
      />

      <Tabs defaultValue="overview" className="space-y-8">
        <TabsList className="bg-muted/50 border overflow-x-auto flex-nowrap w-full justify-start md:justify-center p-1">
          <TabsTrigger value="overview">Overview</TabsTrigger>
          <TabsTrigger value="architecture">Architecture</TabsTrigger>
          <TabsTrigger value="datasets">Datasets</TabsTrigger>
          <TabsTrigger value="models">Models</TabsTrigger>
          <TabsTrigger value="evaluation">Evaluation</TabsTrigger>
          <TabsTrigger value="limitations">Limitations</TabsTrigger>
          <TabsTrigger value="references">References</TabsTrigger>
        </TabsList>

        {/* OVERVIEW */}
        <TabsContent value="overview" className="space-y-12">
          <div className="text-center max-w-3xl mx-auto space-y-4">
            <h2 className="text-3xl font-extrabold tracking-tight">{RESEARCH_OVERVIEW.title}</h2>
            <p className="text-xl text-muted-foreground">{RESEARCH_OVERVIEW.subtitle}</p>
            <p className="text-muted-foreground">{RESEARCH_OVERVIEW.description}</p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-8 max-w-4xl mx-auto">
            <Card>
              <CardContent className="p-8">
                <h3 className="text-xl font-bold mb-4 flex items-center gap-2 text-destructive">
                  <div className="w-2 h-2 rounded-full bg-destructive"></div> HEART
                </h3>
                <ul className="space-y-2 text-muted-foreground list-disc list-inside">
                  {RESEARCH_OVERVIEW.heartPipeline.map((item, i) => (
                    <li key={i}>{item}</li>
                  ))}
                </ul>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="p-8">
                <h3 className="text-xl font-bold mb-4 flex items-center gap-2 text-blue-500">
                  <div className="w-2 h-2 rounded-full bg-blue-500"></div> BRAIN
                </h3>
                <ul className="space-y-2 text-muted-foreground list-disc list-inside">
                  {RESEARCH_OVERVIEW.brainPipeline.map((item, i) => (
                    <li key={i}>{item}</li>
                  ))}
                </ul>
              </CardContent>
            </Card>
          </div>
          
          <div className="max-w-4xl mx-auto">
            <h3 className="text-2xl font-bold mb-8 flex items-center gap-2">
              <Settings2 className="w-6 h-6 text-primary" /> Methodology Pipeline
            </h3>
            <MethodologyTimeline />
          </div>
        </TabsContent>

        {/* ARCHITECTURE */}
        <TabsContent value="architecture" className="space-y-8">
          <div className="max-w-4xl mx-auto">
            <h2 className="text-2xl font-bold mb-4">System Architecture</h2>
            <p className="text-muted-foreground mb-8">
              The framework utilizes parallel task-specific pipelines rather than a universal clinical classifier. 
              Each branch is highly specialized for its respective anatomical domain.
            </p>
            <ArchitectureDiagram />
          </div>
        </TabsContent>

        {/* DATASETS */}
        <TabsContent value="datasets" className="space-y-8">
          <div className="max-w-6xl mx-auto">
            <div className="mb-8">
              <h2 className="text-2xl font-bold mb-4">Dataset Ecosystem</h2>
              <p className="text-muted-foreground bg-muted/50 p-4 rounded border border-border/50">
                <strong>Note:</strong> Dataset roles differ by experiment; no single dataset supports every task. 
                The principal FeEcho4D cardiac cohort contains only dTGA and ToF phenotypes.
              </p>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
              {DATASETS.map((dataset, i) => (
                <DatasetCard key={i} dataset={dataset} />
              ))}
            </div>
          </div>
        </TabsContent>

        {/* MODELS */}
        <TabsContent value="models" className="space-y-8 max-w-4xl mx-auto">
          <h2 className="text-2xl font-bold mb-8">Model Architecture</h2>
          
          <Card className="mb-8">
            <CardContent className="p-8">
              <div className="flex items-start gap-4">
                <Cpu className="w-8 h-8 text-primary shrink-0" />
                <div>
                  <h3 className="text-xl font-bold mb-2">EfficientNet-B0</h3>
                  <ul className="space-y-2 text-muted-foreground text-sm list-disc list-inside mb-4">
                    <li>Primary image classification backbone</li>
                    <li>ImageNet pretrained</li>
                    <li>Used for task-specific classification</li>
                    <li>Used for cardiac image classification</li>
                    <li>Used for brain-related classification tasks</li>
                  </ul>
                </div>
              </div>
            </CardContent>
          </Card>

          <Card className="mb-8">
            <CardContent className="p-8">
              <div className="flex items-start gap-4">
                <Box className="w-8 h-8 text-blue-500 shrink-0" />
                <div>
                  <h3 className="text-xl font-bold mb-2">U-Net</h3>
                  <ul className="space-y-2 text-muted-foreground text-sm list-disc list-inside">
                    <li>Cardiac localization/segmentation</li>
                    <li>Three classes: Background, LV, MYO</li>
                    <li>Used as a structural localization component</li>
                  </ul>
                </div>
              </div>
            </CardContent>
          </Card>

          <Card className="mb-8">
            <CardContent className="p-8">
              <div className="flex items-start gap-4">
                <Camera className="w-8 h-8 text-ai shrink-0" />
                <div>
                  <h3 className="text-xl font-bold mb-2">Grad-CAM</h3>
                  <p className="text-muted-foreground text-sm mb-4">
                    Interpretability method that visualizes image regions contributing to model predictions.
                  </p>
                  <div className="bg-destructive/10 text-destructive text-xs p-3 rounded border border-destructive/20 font-medium">
                    Grad-CAM is an interpretability aid and does not establish clinical correctness, anatomical causality, or diagnostic validity.
                  </div>
                </div>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-8">
              <h3 className="text-xl font-bold mb-4">Experimental Environment</h3>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-6 font-mono text-sm">
                <div>
                  <div className="text-xs text-muted-foreground uppercase mb-1">Python</div>
                  <div>3.10.6</div>
                </div>
                <div>
                  <div className="text-xs text-muted-foreground uppercase mb-1">PyTorch</div>
                  <div>2.13.0+cpu</div>
                </div>
                <div>
                  <div className="text-xs text-muted-foreground uppercase mb-1">Torchvision</div>
                  <div>0.28.0+cpu</div>
                </div>
                <div>
                  <div className="text-xs text-muted-foreground uppercase mb-1">Hardware</div>
                  <div>CPU (CUDA Unavailable)</div>
                </div>
              </div>
              <div className="mt-6 pt-6 border-t">
                <h4 className="font-bold mb-2 text-sm">Preprocessing Pipeline</h4>
                <div className="text-sm text-muted-foreground">
                  Input: 224 × 224 <br/>
                  Processing: Aspect-preserving image transformation, Grayscale → 3-channel RGB, ImageNet normalization, Train-only augmentation.
                </div>
              </div>
            </CardContent>
          </Card>
        </TabsContent>

        {/* EVALUATION */}
        <TabsContent value="evaluation" className="space-y-8">
          <div className="max-w-5xl mx-auto">
            <div className="flex items-center gap-3 mb-6">
              <BarChart2 className="w-8 h-8 text-primary" />
              <h2 className="text-2xl font-bold">Experimental Results</h2>
            </div>
            
            <p className="text-muted-foreground mb-8 bg-muted/50 p-4 rounded border border-border/50">
              <strong>IMPORTANT:</strong> The metrics below represent experimental model results on specified datasets. 
              They do not describe clinical accuracy or real-world diagnostic performance.
            </p>

            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6 mb-12">
              {EVALUATION_METRICS.map((group, i) => (
                <MetricCard key={i} group={group} />
              ))}
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
              <Card>
                <CardContent className="p-8">
                  <h3 className="text-lg font-bold mb-2">Cardiac Class Definition</h3>
                  <div className="space-y-4 mt-4">
                    <div className="flex justify-between items-center pb-2 border-b">
                      <span className="font-medium text-muted-foreground">Normal</span>
                      <span className="font-bold">Healthy</span>
                    </div>
                    <div className="flex justify-between items-center pb-2 border-b">
                      <span className="font-medium text-muted-foreground">CHD</span>
                      <span className="font-bold">dTGA + ToF</span>
                    </div>
                  </div>
                  <p className="text-xs text-muted-foreground mt-4 italic">
                    The principal FeEcho4D cardiac cohort contains only these CHD phenotypes.
                  </p>
                </CardContent>
              </Card>

              <Card>
                <CardContent className="p-8">
                  <h3 className="text-lg font-bold mb-2">External Evaluation (FOCUS)</h3>
                  <p className="text-sm text-muted-foreground mb-4">Technical/domain-shift evaluation — not diagnostic validation.</p>
                  <div className="space-y-4 text-sm">
                    <div className="flex justify-between border-b pb-2">
                      <span className="text-muted-foreground">Dataset Size</span>
                      <span className="font-mono font-bold">300 PNG images</span>
                    </div>
                    <div className="flex justify-between border-b pb-2">
                      <span className="text-muted-foreground">Router Output</span>
                      <span className="font-mono font-bold">300/300 Heart/Thorax</span>
                    </div>
                    <div>
                      <span className="text-muted-foreground mb-2 block">U-Net Output:</span>
                      <ul className="font-mono font-bold pl-4 border-l-2 space-y-1">
                        <li className="text-status-normal">13 VALID</li>
                        <li className="text-status-uncertain">4 UNCERTAIN</li>
                        <li className="text-destructive">283 INVALID</li>
                      </ul>
                    </div>
                  </div>
                </CardContent>
              </Card>
            </div>
            
            <div className="mt-8 p-12 text-center border-2 border-dashed rounded-lg bg-muted/10">
               <h3 className="text-lg font-bold mb-2">ROC Curves & Confusion Matrices</h3>
               <p className="text-muted-foreground text-sm">Available in full research report. Generating visualizations pending complete test set extraction.</p>
            </div>
            
          </div>
        </TabsContent>

        {/* LIMITATIONS */}
        <TabsContent value="limitations">
          <div className="max-w-5xl mx-auto">
            <LimitationCard />
          </div>
        </TabsContent>

        {/* REFERENCES */}
        <TabsContent value="references">
          <div className="max-w-4xl mx-auto">
            <ReferenceList />
          </div>
        </TabsContent>
      </Tabs>

      <ResearchDisclaimer />
    </div>
  )
}
