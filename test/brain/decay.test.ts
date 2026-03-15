import { describe, it, expect } from "vitest";
import { decayWeight, decayAllWeights } from "../../src/brain/decay.js";
import { BrainGraph } from "../../src/brain/graph.js";
import type { BrainNode, BrainEdge } from "../../src/brain/types.js";

describe("decay", () => {
  describe("decayWeight", () => {
    it("rate=1.0 means no decay", () => {
      expect(decayWeight(2.0, 0.5, 1.0)).toBe(2.0);
    });

    it("rate=0.0 means instant snap to prior", () => {
      expect(decayWeight(2.0, 0.5, 0.0)).toBe(0.5);
    });

    it("weight converges toward prior over repeated decays", () => {
      let w = 2.0;
      const prior = 0.5;
      const rate = 0.9;
      for (let i = 0; i < 100; i++) {
        w = decayWeight(w, prior, rate);
      }
      expect(w).toBeCloseTo(prior, 2);
    });

    it("negative weight converges toward prior", () => {
      let w = -3.0;
      const prior = 0.5;
      const rate = 0.9;
      for (let i = 0; i < 100; i++) {
        w = decayWeight(w, prior, rate);
      }
      expect(w).toBeCloseTo(prior, 2);
    });
  });

  describe("decayAllWeights", () => {
    it("decays all edges in graph", () => {
      const graph = new BrainGraph();
      const node = (id: string): BrainNode => ({
        id, kind: "chunk", content: "", embedding: null, sourceUri: null,
        trust: "scanner", tags: [], tokenCount: 0, metadata: {},
        createdAt: 0, updatedAt: 0,
      });
      const edge = (s: string, t: string, w: number): BrainEdge => ({
        source: s, target: t, kind: "learned", weight: w, prior: 0.5,
        metadata: {}, decayedAt: 0, createdAt: 0,
      });

      graph.addNode(node("a"));
      graph.addNode(node("b"));
      graph.addNode(node("c"));
      graph.addEdge(edge("a", "b", 2.0));
      graph.addEdge(edge("b", "c", -1.0));

      decayAllWeights(graph, 0.5, 1000);

      const ab = graph.getEdge("a", "b");
      const bc = graph.getEdge("b", "c");
      expect(ab?.weight).toBeCloseTo(1.25); // 2.0 * 0.5 + 0.5 * 0.5
      expect(bc?.weight).toBeCloseTo(-0.25); // -1.0 * 0.5 + 0.5 * 0.5
      expect(ab?.decayedAt).toBe(1000);
      expect(bc?.decayedAt).toBe(1000);
    });
  });
});
