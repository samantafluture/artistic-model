# Technical Design Document: The Arche-Signal System

**Version:** 2.0 — Refined & Phased
**Author:** Sam (with Claude architectural review)
**Date:** February 2026
**Budget Constraint:** ≤ $10/month ongoing, minimal one-time costs
**Status:** Draft — Ready for implementation planning

---

## 1. Executive Summary

The Arche-Signal System is a personal AI art pipeline that translates philosophical thought into glitch art and generative visuals. It is **not** a generic image generator — it is a "Cybernetic Double" trained on your specific aesthetic vocabulary, enriched by your philosophical framework via Retrieval-Augmented Generation.

The system has two trained/configured components:

- **Flux.1 LoRA** — A lightweight fine-tune (~4MB file) that encodes your visual style. This is the only component that requires GPU training.
- **RAG Knowledge Base** — A vector database of your philosophy notes, essays, and tagged artwork metadata. This requires no training — only ingestion and embedding.

Everything else (orchestration, prompt enrichment, output formatting) is application code you write in TypeScript.

### What Changed From v1

| v1 (Original TDD) | v2 (This Document) |
|---|---|
| All layers built simultaneously | 4 sequential phases with clear "done" gates |
| Arduino as core component | Arduino removed from scope (future extension) |
| Vague "AI Agents" for multiple tasks | Specific, scoped agent roles with concrete implementations |
| Unclear cost model | Per-phase cost breakdown, total ≤ $10/month |
| Cloud beginner assumptions | Leverages Sam's existing VPS + serverless experience |

---

## 2. Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                    ORCHESTRATOR (TypeScript)             │
│                    Hostinger VPS / Vercel                │
│                                                         │
│  ┌─────────────┐    ┌──────────────┐    ┌────────────┐  │
│  │  Seed Input  │───▶│ RAG Enricher │───▶│  HD Prompt │  │
│  │  (concept)   │    │ (ChromaDB +  │    │  Builder   │  │
│  │              │    │  LLM query)  │    │            │  │
│  └─────────────┘    └──────────────┘    └─────┬──────┘  │
│                                               │         │
│  ┌─────────────┐    ┌──────────────┐    ┌─────▼──────┐  │
│  │  Output      │◀──│  Post-Process│◀───│  Flux.1    │  │
│  │  Pipeline    │    │  (upscale,   │    │  + LoRA    │  │
│  │  (multi-res) │    │   format)    │    │  (fal.ai)  │  │
│  └─────────────┘    └──────────────┘    └────────────┘  │
└─────────────────────────────────────────────────────────┘
```

### Data Flow (Single Generation)

1. **Input**: You provide a "seed" — a philosophical concept, a phrase, a mood.
2. **RAG Enrichment**: The orchestrator queries your knowledge base for relevant philosophical context.
3. **Prompt Construction**: An LLM (Claude API or local Llama) weaves the seed + retrieved context into a "High-Density Prompt" — rich, specific, aesthetically loaded.
4. **Image Generation**: The HD Prompt is sent to Flux.1 [dev] with your LoRA applied.
5. **Post-Processing**: Output is formatted for the target medium (social, print, installation).
6. **Delivery**: Image is saved/published to the appropriate channel.

---

## 3. Phase 0: Dataset Preparation (Week 1–2)

**Goal:** Prepare everything needed before touching any cloud services.
**Cost:** $0
**Tools:** Local machine, Affinity Designer/Photo, Claude (for captioning assistance)

### 3.1 Art Dataset for LoRA Training

**Requirements:**
- 15–50 images of your glitch art / generative visuals
- Consistent square crop (1024×1024 recommended for Flux.1)
- High quality, no watermarks, no text overlays
- Representative of the style you want the model to learn

**Captioning Strategy (Critical):**
Each image needs a text caption that describes it. This is where most LoRA projects fail — generic captions produce generic outputs. Your captions must encode your philosophical-aesthetic vocabulary.

Bad caption:
> "A blue glitchy image with distortion"

Good caption:
> "Arche-signal glitch art, CRT phosphor decay in deep cyan, horizontal scan line interference, digital entropy dissolving a geometric grid, melancholic signal loss aesthetic"

**Captioning Workflow:**
1. Create a folder: `~/arche-dataset/`
2. Place all images as `001.png`, `002.png`, etc.
3. For each image, create a matching `001.txt`, `002.txt` caption file
4. Use a consistent "trigger word" in every caption (e.g., `arche-signal` or `surpride-glitch`) — this is how you'll activate the LoRA during inference
5. Claude Code can help batch-generate draft captions from your images, which you then refine

**Checklist:**
- [ ] 15–50 images selected and cropped to 1024×1024
- [ ] Each image has a `.txt` caption file with trigger word
- [ ] Captions use your specific aesthetic vocabulary (not generic descriptions)
- [ ] Dataset zipped and ready to upload to cloud storage

### 3.2 Philosophy Knowledge Base (For RAG — Phase 2)

Start organizing now, but this isn't blocking Phase 1.

**Collect into a single directory (`~/arche-knowledge/`):**
- Existing philosophy notes and essays (any format: markdown, PDF, .txt, .docx)
- Media studies references and your annotations
- Artist statements or descriptions of your own work
- Key quotes or passages you frequently reference
- Concept maps or taxonomies of your aesthetic vocabulary

**Suggested Structure:**
```
~/arche-knowledge/
├── essays/           # Your written philosophy pieces
├── notes/            # Informal notes, observations
├── references/       # Annotated excerpts from other thinkers
├── art-metadata/     # Descriptions/tags for your existing art
└── vocabulary.md     # Your personal aesthetic glossary
```

The `vocabulary.md` is particularly important — it becomes the "Rosetta Stone" that lets the RAG system map between your philosophical concepts and visual parameters.

---

## 4. Phase 1: LoRA Training (Week 2–3)

**Goal:** Train a Flux.1 LoRA that captures your visual style.
**Cost:** $1–5 one-time (RunPod GPU rental)
**Tools:** RunPod, `ai-toolkit` or `kohya_ss`, Claude Code for scripting

### 4.1 Training Platform Options

| Option | Cost | Difficulty | Notes |
|---|---|---|---|
| **RunPod (Recommended)** | ~$0.40–0.76/hr (A40/A100) | Medium | Full control, 30–60 min training |
| Google Colab (Free tier) | $0 | High | Unstable, may disconnect, limited VRAM |
| Kaggle Notebooks | $0 | High | 30hr/week GPU quota, P100 only |
| Replicate training API | ~$3–5 per run | Low | Easiest — upload images, get LoRA back |
| CivitAI training | ~$3–5 per run | Low | Built-in community, easy workflow |

**Recommended path:** Start with **Replicate or CivitAI** for your first LoRA (lowest friction, $3–5). Once you understand the output quality and want to iterate on hyperparameters, switch to **RunPod** for full control.

### 4.2 Training with Replicate (Simplest Path)

```bash
# Install Replicate CLI
npm install -g replicate

# Or use the API directly from TypeScript
```

```typescript
import Replicate from "replicate";

const replicate = new Replicate();

const training = await replicate.trainings.create(
  "ostris",
  "flux-dev-lora-trainer",
  "v1",
  {
    destination: "your-username/arche-signal-lora",
    input: {
      input_images: "https://your-storage.com/arche-dataset.zip",
      trigger_word: "arche-signal",
      steps: 1000,           // Start here, adjust based on results
      learning_rate: 0.0004, // Default for Flux LoRA
      batch_size: 1,
      resolution: "1024",
      lora_rank: 16,         // Good balance of quality vs file size
    },
  }
);
```

### 4.3 Training with RunPod (Full Control)

**Setup (one-time):**
1. Create a RunPod account, add $5 credit
2. Launch a pod with the `RunPod Pytorch 2.1` template
3. Select an A40 (48GB VRAM, ~$0.40/hr) — sufficient for Flux LoRA
4. Attach a network volume for persistent storage

**Training Script (using ai-toolkit):**
```bash
# On the RunPod pod
git clone https://github.com/ostris/ai-toolkit
cd ai-toolkit
pip install -r requirements.txt

# Upload your dataset
# Configure training YAML (see 4.4)
python run.py config/arche-signal.yaml
```

### 4.4 Training Configuration

```yaml
# arche-signal.yaml
job: extension
config:
  name: "arche-signal-v1"
  process:
    - type: "sd_trainer"
      training_folder: "output"
      device: cuda:0
      network:
        type: "lora"
        linear: 16        # LoRA rank
        linear_alpha: 16
      save:
        dtype: float16
        save_every: 250
      datasets:
        - folder_path: "/workspace/arche-dataset"
          caption_ext: ".txt"
          resolution: 1024
          batch_size: 1
      train:
        batch_size: 1
        steps: 1000
        gradient_accumulation_steps: 1
        train_unet: true
        train_text_encoder: false
        gradient_checkpointing: true
        noise_scheduler: "flowmatch"
        optimizer: "adamw8bit"
        lr: 4e-4
      model:
        name_or_path: "black-forest-labs/FLUX.1-dev"
        is_flux: true
        quantize: true  # Enables training on lower VRAM
```

### 4.5 Evaluating Your LoRA

After training, generate test images with varied prompts:

```
"arche-signal, portrait dissolving into scan lines"
"arche-signal, urban landscape with CRT phosphor bleed"
"arche-signal, abstract meditation on digital entropy"
"a photograph of a cat"  ← (control: should NOT look like your style)
```

**Quality Checklist:**
- [ ] Trigger word activates the style consistently
- [ ] Style is recognizable but not overfitted (can handle new subjects)
- [ ] Without trigger word, base model behaves normally
- [ ] No artifacts or training defects (burned-in text, repeated patterns)

**If results are poor:**
- Underfitting (style not learned): Increase steps to 1500–2000, or improve captions
- Overfitting (everything looks identical): Reduce steps, increase dataset diversity
- Wrong style captured: Review captions — the model learns what you describe

### 4.6 LoRA Output

Your trained LoRA is a single `.safetensors` file (~4–80MB depending on rank). Store it:
- Locally as backup
- On HuggingFace (free, private repo) for API access
- Upload to fal.ai or Replicate for inference

**Phase 1 Gate:** You can generate images in your style via API using the trigger word. ✓

---

## 5. Phase 2: RAG Knowledge Base (Week 3–5)

**Goal:** Build a searchable knowledge base from your philosophy notes that enriches generation prompts.
**Cost:** $0 (all local or free tier)
**Tools:** ChromaDB (local), sentence-transformers, Node.js/TypeScript

### 5.1 Why RAG Instead of Fine-Tuning an LLM

Fine-tuning an LLM on your philosophy notes would cost $50–500+ and produce marginal results for a small corpus. RAG gives you:
- **Zero training cost** — embedding is a one-time local operation
- **Updatable** — add new notes without retraining anything
- **Transparent** — you can see exactly what context was retrieved
- **Uses the best LLM available** — Claude or GPT-4 for reasoning, your notes for knowledge

### 5.2 Architecture

```
Seed Concept ──▶ Embedding ──▶ Vector Search ──▶ Top-K Chunks
                                                      │
                                                      ▼
                                    LLM (Claude API / local Llama)
                                    + Retrieved Philosophical Context
                                    + Your Aesthetic Vocabulary
                                                      │
                                                      ▼
                                              High-Density Prompt
```

### 5.3 Implementation (TypeScript + ChromaDB)

**Why ChromaDB over Pinecone:** For your scale (hundreds to low thousands of documents), ChromaDB runs locally with zero cost and zero latency. Pinecone's free tier works too but adds network dependency.

```bash
# Install dependencies
npm install chromadb chromadb-default-embed
```

```typescript
// src/knowledge-base.ts
import { ChromaClient, Collection } from "chromadb";

const client = new ChromaClient();

// Create or get the collection
const collection = await client.getOrCreateCollection({
  name: "arche-knowledge",
  metadata: { "hnsw:space": "cosine" },
});

// Ingest a document
async function ingestDocument(
  id: string,
  text: string,
  metadata: {
    source: string;
    type: "essay" | "note" | "reference" | "art-metadata";
    tags?: string[];
  }
) {
  // ChromaDB handles embedding automatically with the default model
  await collection.add({
    ids: [id],
    documents: [text],
    metadatas: [metadata],
  });
}

// Query for relevant context
async function queryContext(seed: string, nResults = 5) {
  const results = await collection.query({
    queryTexts: [seed],
    nResults,
  });
  return results.documents[0]; // Array of relevant text chunks
}
```

### 5.4 Document Chunking Strategy

Your philosophy notes need to be split into meaningful chunks before embedding. The chunking strategy matters — too large and retrieval is imprecise, too small and context is lost.

**Recommended approach:**
- Essays: Split by paragraph or section (300–500 words per chunk)
- Notes: Keep as-is if short; split if longer than 500 words
- Art metadata: One chunk per artwork (description + tags + philosophical mapping)
- Vocabulary entries: One chunk per concept

```typescript
// Simple paragraph-based chunker
function chunkDocument(text: string, maxWords = 400): string[] {
  const paragraphs = text.split(/\n\n+/);
  const chunks: string[] = [];
  let current = "";

  for (const para of paragraphs) {
    if ((current + para).split(/\s+/).length > maxWords && current) {
      chunks.push(current.trim());
      current = para;
    } else {
      current += "\n\n" + para;
    }
  }
  if (current.trim()) chunks.push(current.trim());
  return chunks;
}
```

### 5.5 The Curator Agent: Art-Philosophy Mapping

This is the agent from your original TDD that bridges visuals and concepts. It runs once per artwork during ingestion.

```typescript
// Uses Claude API to generate philosophical metadata for your art
async function curateArtwork(imagePath: string, existingCaption: string) {
  const response = await anthropic.messages.create({
    model: "claude-sonnet-4-20250514",
    max_tokens: 500,
    messages: [{
      role: "user",
      content: [
        { type: "image", source: { type: "base64", media_type: "image/png", data: imageBase64 } },
        { type: "text", text: `You are a media archaeology curator analyzing glitch art.
Given this artwork and its caption: "${existingCaption}"
Generate a philosophical metadata entry with:
1. Dominant aesthetic signals (3-5 descriptors)
2. Philosophical resonances (which thinkers/concepts does this evoke?)
3. Technical medium references (what analog/digital processes does this reference?)
4. Emotional frequency (the mood-as-signal)
Return as structured JSON.` }
      ]
    }]
  });
  return JSON.parse(response.content[0].text);
}
```

### 5.6 File Watcher for Continuous Ingestion

```typescript
// Uses chokidar to watch your knowledge directory
import { watch } from "chokidar";

const watcher = watch("~/arche-knowledge/**/*.{md,txt,pdf}", {
  persistent: true,
  ignoreInitial: false,
});

watcher.on("add", async (path) => {
  console.log(`New document detected: ${path}`);
  const content = await readFile(path, "utf-8");
  const chunks = chunkDocument(content);

  for (let i = 0; i < chunks.length; i++) {
    await ingestDocument(
      `${basename(path)}-chunk-${i}`,
      chunks[i],
      { source: path, type: inferType(path) }
    );
  }
});
```

**Phase 2 Gate:** You can query your knowledge base with a concept and get relevant philosophical context back. ✓

---

## 6. Phase 3: The Orchestrator (Week 5–7)

**Goal:** Connect RAG + LoRA into a single pipeline that takes a seed concept and produces styled art.
**Cost:** ~$0–5/month (Claude API free tier or pay-per-use, fal.ai free tier)
**Tools:** TypeScript, Fastify (on Hostinger VPS), fal.ai API

### 6.1 The Prompt Construction Pipeline

This is the core intelligence of the system — the "Semiotic Brain" from your original TDD.

```typescript
// src/orchestrator.ts
import Anthropic from "@anthropic-ai/sdk";
import { fal } from "@fal-ai/client";
import { queryContext } from "./knowledge-base";

const anthropic = new Anthropic();

async function generateFromSeed(seed: string) {
  // Step 1: Retrieve philosophical context
  const context = await queryContext(seed, 5);

  // Step 2: Construct High-Density Prompt via LLM
  const promptResponse = await anthropic.messages.create({
    model: "claude-sonnet-4-20250514",
    max_tokens: 300,
    system: `You are the Semiotic Brain of the Arche-Signal System.
Your role is to translate philosophical concepts into visual generation prompts.
You must always include the trigger word "arche-signal" at the start.
Your prompts should be dense with visual and medium-specific language.
Reference analog/digital media processes (CRT, VHS, floppy, modem).
Never use generic art description language.

AESTHETIC VOCABULARY (always draw from these):
- Signal decay, phosphor bleed, scan line interference
- Digital entropy, bit rot, magnetic remnants
- Cathode glow, electromagnetic residue
- Temporal compression, analog ghost, data fossil`,
    messages: [{
      role: "user",
      content: `SEED CONCEPT: "${seed}"

RETRIEVED PHILOSOPHICAL CONTEXT:
${context.join("\n---\n")}

Generate a single, dense image generation prompt (max 150 words) that translates this philosophical seed into visual language for glitch art generation. The prompt must begin with "arche-signal" and encode the philosophical weight of the concept into visual parameters.`
    }]
  });

  const hdPrompt = promptResponse.content[0].text;
  console.log("HD Prompt:", hdPrompt);

  // Step 3: Generate image with Flux + LoRA
  const result = await fal.subscribe("fal-ai/flux-lora", {
    input: {
      prompt: hdPrompt,
      lora_url: "https://huggingface.co/your-username/arche-signal-lora/resolve/main/arche-signal.safetensors",
      lora_scale: 0.85,  // 0.7-1.0, tune to taste
      num_images: 1,
      image_size: "square_hd",  // 1024x1024
      num_inference_steps: 28,
      guidance_scale: 3.5,
    },
  });

  return {
    prompt: hdPrompt,
    image_url: result.images[0].url,
    context_used: context,
  };
}
```

### 6.2 Multi-Resolution Output Pipeline

Since your art targets three different media, you need resolution-appropriate outputs.

| Target | Resolution | Format | Post-Processing |
|---|---|---|---|
| Social Media | 1024×1024 | JPEG/WebP | Light sharpening, sRGB color space |
| Physical Prints | 4096×4096+ | PNG/TIFF | Upscale via Real-ESRGAN, CMYK conversion |
| Installations | Variable (up to 8K) | PNG | Upscale, no compression, full color depth |

```typescript
// src/output-pipeline.ts
type OutputTarget = "social" | "print" | "installation";

async function processOutput(imageUrl: string, targets: OutputTarget[]) {
  const outputs: Record<string, string> = {};

  // Download base image (1024x1024 from Flux)
  const baseImage = await downloadImage(imageUrl);

  for (const target of targets) {
    switch (target) {
      case "social":
        // 1024x1024, optimized JPEG
        outputs.social = await sharp(baseImage)
          .sharpen({ sigma: 0.5 })
          .jpeg({ quality: 90 })
          .toFile(`output/social/${timestamp()}.jpg`);
        break;

      case "print":
        // Upscale 4x via Real-ESRGAN API (fal.ai has this)
        const upscaled = await fal.subscribe("fal-ai/real-esrgan", {
          input: { image_url: imageUrl, scale: 4 },
        });
        outputs.print = upscaled.image.url;
        break;

      case "installation":
        // Upscale + preserve maximum quality
        const hiRes = await fal.subscribe("fal-ai/real-esrgan", {
          input: { image_url: imageUrl, scale: 4 },
        });
        outputs.installation = await sharp(await downloadImage(hiRes.image.url))
          .png({ compressionLevel: 0 })
          .toFile(`output/installation/${timestamp()}.png`);
        break;
    }
  }

  return outputs;
}
```

### 6.3 API / CLI Interface

Expose the pipeline via both a CLI (for local use) and an HTTP API (for future integrations).

```typescript
// CLI usage
// npx tsx src/cli.ts "Heidegger's concept of Gestell as digital infrastructure"

// HTTP API (Fastify on your Hostinger VPS)
app.post("/generate", async (req, reply) => {
  const { seed, targets = ["social"] } = req.body;
  const result = await generateFromSeed(seed);
  const outputs = await processOutput(result.image_url, targets);
  return { ...result, outputs };
});
```

**Phase 3 Gate:** You can type a philosophical concept and receive a styled image in your aesthetic. ✓

---

## 7. Phase 4: Workflow Refinement (Ongoing)

**Goal:** Polish the system for daily creative use.
**Cost:** Within existing $10/month budget

### 7.1 Batch Generation Mode

Generate series of related works from a single philosophical thread:

```typescript
async function generateSeries(theme: string, variations: number = 5) {
  const seeds = await anthropic.messages.create({
    model: "claude-sonnet-4-20250514",
    max_tokens: 500,
    messages: [{
      role: "user",
      content: `Given the theme "${theme}", generate ${variations} distinct
      philosophical seed concepts that explore different facets of this idea.
      Return as a JSON array of strings.`
    }]
  });

  const concepts = JSON.parse(seeds.content[0].text);
  return Promise.all(concepts.map(generateFromSeed));
}
```

### 7.2 Style Interpolation

Blend your LoRA with different base styles or other LoRAs:

```typescript
// Adjust LoRA strength for subtle vs. strong style influence
const subtleStyle = { lora_scale: 0.5 };    // Hint of your aesthetic
const fullStyle = { lora_scale: 1.0 };       // Full Arche-Signal
const overdrivenStyle = { lora_scale: 1.3 }; // Pushed beyond training
```

### 7.3 Feedback Loop

Save generation metadata for future refinement:

```typescript
interface GenerationLog {
  timestamp: string;
  seed: string;
  hdPrompt: string;
  contextRetrieved: string[];
  loraScale: number;
  rating?: 1 | 2 | 3 | 4 | 5;  // Your manual rating
  notes?: string;                 // What worked / didn't
}
```

This log becomes training data for improving your prompt construction over time.

---

## 8. Cost Model

### Monthly Steady-State Budget (~$10/month)

| Service | Usage | Cost |
|---|---|---|
| **fal.ai inference** | ~100–200 images/month | $0–3 (free tier: ~$5 credit/month) |
| **Claude API** (prompt enrichment) | ~200 calls/month | $0–2 (Sonnet is ~$0.003/call at this size) |
| **Real-ESRGAN upscaling** | ~20 prints/month | $0–1 |
| **ChromaDB** | Local on VPS | $0 |
| **Hostinger VPS** | Already owned | $0 (sunk cost) |
| **HuggingFace** | LoRA hosting (private repo) | $0 |
| **Total** | | **~$3–6/month** |

### One-Time Costs

| Item | Cost |
|---|---|
| First LoRA training (Replicate) | ~$3–5 |
| Subsequent LoRA iterations (RunPod) | ~$1–3 each |
| RunPod initial credit | $5 minimum deposit |

### Free-Tier Alternatives (If $0 Is Essential)

| Component | Free Alternative | Tradeoff |
|---|---|---|
| LoRA training | Google Colab / Kaggle | Unreliable, disconnections, slower |
| Inference | Replicate free tier or ComfyUI locally | Limited calls or requires local GPU |
| LLM for prompts | Local Llama 3 (8B) via Ollama | Lower quality prompt construction |
| Upscaling | Local Real-ESRGAN | Requires decent GPU |

---

## 9. Tech Stack Summary

| Layer | Technology | Where It Runs |
|---|---|---|
| Orchestrator | TypeScript + Fastify | Hostinger VPS |
| Vector DB | ChromaDB | Hostinger VPS (local) |
| LLM (Prompt Enrichment) | Claude API (Sonnet) | Anthropic Cloud |
| Image Generation | Flux.1 [dev] + LoRA | fal.ai Serverless |
| Upscaling | Real-ESRGAN | fal.ai Serverless |
| Image Processing | Sharp (Node.js) | Hostinger VPS |
| LoRA Storage | HuggingFace (private) | HuggingFace Cloud |
| Knowledge Files | Markdown in Git repo | Local + GitHub |

---

## 10. Implementation Checklist

### Phase 0: Dataset Preparation ⬜
- [ ] Select 15–50 representative glitch art pieces
- [ ] Crop/resize all to 1024×1024
- [ ] Write caption `.txt` files with trigger word and aesthetic vocabulary
- [ ] Begin organizing philosophy notes into `~/arche-knowledge/`
- [ ] Draft `vocabulary.md` (aesthetic glossary)

### Phase 1: LoRA Training ⬜
- [ ] Create Replicate or CivitAI account
- [ ] Upload dataset and run first training
- [ ] Evaluate outputs with test prompts
- [ ] Iterate if needed (adjust steps, captions, dataset)
- [ ] Upload final LoRA to HuggingFace

### Phase 2: RAG Knowledge Base ⬜
- [ ] Set up ChromaDB on VPS
- [ ] Build ingestion pipeline for markdown/txt files
- [ ] Chunk and embed existing philosophy notes
- [ ] Run Curator Agent on art collection to generate metadata
- [ ] Set up file watcher for continuous ingestion
- [ ] Test retrieval quality with sample queries

### Phase 3: Orchestrator Pipeline ⬜
- [ ] Set up fal.ai account and API key
- [ ] Implement prompt enrichment chain (RAG → LLM → HD Prompt)
- [ ] Connect to Flux inference with LoRA
- [ ] Build multi-resolution output pipeline
- [ ] Create CLI interface
- [ ] Deploy HTTP API on Hostinger VPS

### Phase 4: Workflow Refinement ⬜
- [ ] Add batch generation mode
- [ ] Implement generation logging
- [ ] Build simple web UI (optional)
- [ ] First complete art series generated end-to-end

---

## 11. Future Extensions (Not In Scope)

These are documented for future consideration but explicitly excluded from the current implementation:

- **Arduino/Sensor Integration**: Physical signals (light, EMF, bit-error rates) as generation seeds. Would require ESP32 → serverless endpoint → orchestrator pipeline.
- **Real-Time Installation Mode**: WebSocket-based live generation for gallery installations.
- **Multi-LoRA Blending**: Training multiple LoRAs for different sub-styles and blending them dynamically.
- **Community/Social Layer**: Allowing others to input seeds into your system and receive art.

---

## 12. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| LoRA doesn't capture style | Medium | High | Invest time in captioning; iterate on training |
| fal.ai free tier is insufficient | Low | Medium | Switch to Replicate or self-host on RunPod |
| RAG retrieval quality is poor | Medium | Medium | Improve chunking; add more structured metadata |
| Flux.1 model gets deprecated | Low | High | LoRA technique transfers to successor models |
| Claude API costs spike | Low | Low | Switch to local Llama for prompt enrichment |
| Philosophy notes too sparse | Medium | Medium | Phase 2 includes creating new content, not just organizing |

---

*This is a living document. Update it as each phase completes and new learnings emerge.*
