import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { content } from "./content.mjs";

const [tool, skill, python, output, examples] = process.argv.slice(2);
if (!tool || !skill || !python || !output) {
  throw new Error("Pass Artifact Tool, presentation skill, Python and output filename.");
}
const via = filename => import(pathToFileURL(filename).href);
const { Presentation, PresentationFile } = await via(path.join(tool, "dist/artifact_tool.mjs"));
const { finalizePresentation, makeSpeakerNotesParagraphs } = await via(path.join(skill, "container_tools/artifact_tool_utils.mjs"));
const { defineLayoutSlot, fillLayoutSlot, addSlideNumber } = await via(path.join(skill, "container_tools/native_layout_slots.mjs"));
const folder = path.dirname(fileURLToPath(import.meta.url));
const root = path.dirname(folder);
const build = await fs.mkdtemp(path.join(folder, "build-"));
const out = path.resolve(folder, output);
const resultPaths = {
  training: "training_summary.json", gate: "gate.json", fusion: "policy_validation.json",
  final: "final_summary.json",
};
const results = {};
if (examples) results.examples = path.resolve(examples);
try {
  await fs.access(path.join(root, "results", "offline_validation.csv"));
  results.offline = true;
} catch (error) {
  if (error.code !== "ENOENT") throw error;
}
for (const [name, filename] of Object.entries(resultPaths)) {
  try {
    results[name] = JSON.parse(await fs.readFile(path.join(root, "results", filename), "utf8"));
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
  }
}
const data = content(results);
const deck = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const family = "Microsoft YaHei", ink = "#173747", accent = "#076F69", subdued = "#45606B";
const none = { style: "solid", fill: "none", width: 0 };
const p = (left, top, width, height) => ({ left, top, width, height });
const style = (points, color=ink, bold=false) => ({
  typeface: family, fontFamily: family, fontSize: points + "pt", color, bold,
  verticalAlignment: "middle", insets: 0,
});
const master = deck.masters.add("研究报告");
const layout = deck.layouts.add("内容");
layout.setParentLayoutId(master.id);
const heading = defineLayoutSlot(layout, { name: "Title", type: "title", index: 0, position: p(64, 42, 1140, 82), style: style(32, ink, true) });
const subtitle = defineLayoutSlot(layout, { name: "Subtitle", type: "subtitle", index: 1, position: p(66, 134, 1136, 50), style: style(17, subdued) });
addSlideNumber(master, { position: p(1160, 672, 55, 24), style: style(12, subdued) });

function text(slide, name, value, position, size, color=ink, bold=false, fill="none") {
  const shape = slide.shapes.add({ name, geometry: "textbox", position, fill, line: none });
  shape.text = value;
  shape.text.style = style(size, color, bold);
  return shape;
}

for (const page of data) {
  const slide = page.cover ? deck.slides.add() : deck.slides.add({ layoutId: layout.id });
  slide.background.fill = page.cover ? ink : "#FFFFFF";
  if (page.cover) {
    text(slide, "课程", "SI252 强化学习课程项目", p(76, 104, 1128, 50), 19, "#81D8CB");
    text(slide, "Title", page.title, p(72, 227, 1130, 124), 55, "#FFFFFF", true);
    text(slide, "Subtitle", page.subtitle, p(76, 386, 1128, 70), 26, "#E3F2EF");
    text(slide, "English title", "Small Networks, Shared Mistakes", p(78, 502, 1126, 45), 19, "#81D8CB");
  } else {
    fillLayoutSlot(slide, heading, page.title);
    if (page.subtitle) fillLayoutSlot(slide, subtitle, page.subtitle);
    if (page.image) {
      const filename = path.isAbsolute(page.image) ? page.image : path.join(root, "results", page.image);
      const bytes = await fs.readFile(filename);
      slide.images.add({
        blob: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
        contentType: "image/png", alt: page.title, fit: "contain", position: p(64, 198, 1152, 370),
      });
      text(slide, "读图", page.foot, p(72, 593, 1120, 52), 18, subdued);
    }
    if (page.flow) {
      for (const [i, label] of page.flow.entries()) {
        const box = text(slide, "流程 " + i, label, p(70 + i * 287, 224, 228, 72), 20, accent, true, "#E9F3F1");
        box.text.alignment = "center";
        if (i < 3) {
          slide.shapes.add({
            name: "连接 " + i, geometry: "rightArrow", position: p(310 + i * 287, 246, 32, 30),
            fill: accent, line: none,
          });
        }
      }
    }
    for (const [i, [label, body]] of (page.entries || []).entries()) {
      const at = (page.flow ? 344 : 216) + i * 99;
      text(slide, "主题 " + i, label, p(69, at, 325, 75), 22, accent, true);
      text(slide, "说明 " + i, body, p(407, at, 795, 75), 19);
    }
  }
  slide.speakerNotes.text = makeSpeakerNotesParagraphs({ sources: page.source.split("\n") });
}

const candidate = path.join(build, "candidate.pptx");
await (await PresentationFile.exportPptx(deck)).save(candidate);
for (const [index, slide] of deck.slides.items.entries()) {
  const image = await deck.export({ slide, format: "png", scale: 0.83 });
  await fs.writeFile(path.join(build, "slide-" + String(index + 1).padStart(2, "0") + ".png"), new Uint8Array(await image.arrayBuffer()));
}
await fs.mkdir(path.dirname(out), { recursive: true });
const validated = await fs.mkdtemp(path.join(build, "validated-"));
const verifiedFile = path.join(validated, path.basename(out));
await finalizePresentation({
  workspaceDir: root, candidatePath: candidate, finalPath: verifiedFile, pythonExecutable: python,
  integrityValidatorPath: path.join(skill, "container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(skill, "container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs: ["--expected-slide-size-emu", "12192000,6858000", "--validate-bullet-geometry"],
  requestedSlideCount: data.length, explicitTotalSlideCount: data.length, maxTotalSlideCount: 20,
  fontPolicy: { basis: "design", families: [family], scriptFonts: { ea: family } },
  verifyArtifactToolImport: true, receiptPath: path.join(build, "validation.json"),
});
await fs.copyFile(verifiedFile, out);
console.log(out);
console.log(build);
