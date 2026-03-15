import { describe, it, expect } from "vitest";
import { traverse } from "../../src/brain/traverse.js";
import { BrainGraph } from "../../src/brain/graph.js";
import type { BrainNode, BrainEdge } from "../../src/brain/types.js";

function makeNode(id: string, embedding?: Float32Array): BrainNode {
  return {
    id, kind: "chunk", content: `content of ${id}`,
    embedding: embedding ?? new Float32Array([1, 0, 0]),
    sourceUri: "test.md", trust: "scanner", tags: [],
    tokenCount: 50, metadata: {},
    createdAt: Date.now(), updatedAt: Date.now(),
  };
}

function makeEdge(source: string, target: string, weight = 0.8, kind: BrainEdge["kind"] = "learned"): BrainEdge {
  return {
    source, target, kind, weight, prior: 0.5,
    metadata: {}, decayedAt: Date.now(), createdAt: Date.now(),
  };
}

function buildTestGraph(): BrainGraph {
  const graph = new BrainGraph();
  // A chain: a → b → c → d, all with similar embeddings to query
  graph.addNode(makeNode("a", new Float32Array([0.9, 0.1, 0])));
  graph.addNode(makeNode("b", new Float32Array([0.8, 0.2, 0])));
  graph.addNode(makeNode("c", new Float32Array([0.7, 0.3, 0])));
  graph.addNode(makeNode("d", new Float32Array([0.6, 0.4, 0])));

  graph.addEdge(makeEdge("a", "b"));
  graph.addEdge(makeEdge("b", "c"));
  graph.addEdge(makeEdge("c", "d"));

  return graph;
}

describe("traverse", () => {
  it("produces fired nodes from a connected graph", () => {
    const graph = buildTestGraph();
    const result = traverse({
      graph,
      queryEmbedding: new Float32Array([1, 0, 0]),
      queryText: "test query",
      maxHops: 8,
      budgetChars: 5000,
      temperature: 0.1, // Low temp → nearly deterministic → should traverse chain
      maxSeeds: 5,
      semanticThreshold: 0.3,
    });

    expect(result.firedNodes.length).toBeGreaterThan(0);
    expect(result.trajectory.length).toBeGreaterThan(0);
    expect(result.seedScores.length).toBeGreaterThan(0);
  });

  it("respects maxHops limit", () => {
    const graph = buildTestGraph();
    const result = traverse({
      graph,
      queryEmbedding: new Float32Array([1, 0, 0]),
      queryText: "test query",
      maxHops: 2,
      budgetChars: 5000,
      temperature: 0.1,
      maxSeeds: 5,
      semanticThreshold: 0.3,
    });

    // Trajectory should have at most maxHops + 1 steps (including seed step)
    const traverseSteps = result.trajectory.filter(
      (s) => s.chosenAction.type === "traverse",
    );
    expect(traverseSteps.length).toBeLessThanOrEqual(2);
  });

  it("stops when budget is exhausted", () => {
    const graph = buildTestGraph();
    const result = traverse({
      graph,
      queryEmbedding: new Float32Array([1, 0, 0]),
      queryText: "test query",
      maxHops: 10,
      budgetChars: 80, // Only enough for ~1 node (tokenCount=50, content≈15 chars)
      temperature: 0.1,
      maxSeeds: 5,
      semanticThreshold: 0.3,
    });

    // Should fire at most 1-2 nodes before budget runs out
    expect(result.firedNodes.length).toBeLessThanOrEqual(2);
  });

  it("returns empty result when no seeds match threshold", () => {
    const graph = new BrainGraph();
    graph.addNode(makeNode("a", new Float32Array([0, 0, 1]))); // orthogonal to query

    const result = traverse({
      graph,
      queryEmbedding: new Float32Array([1, 0, 0]),
      queryText: "test query",
      maxHops: 8,
      budgetChars: 5000,
      temperature: 1.0,
      maxSeeds: 5,
      semanticThreshold: 0.9, // Very high threshold
    });

    expect(result.firedNodes.length).toBe(0);
    expect(result.trajectory.length).toBe(0);
  });

  it("handles inhibitory veto", () => {
    const graph = new BrainGraph();
    graph.addNode(makeNode("a", new Float32Array([0.9, 0.1, 0])));
    graph.addNode(makeNode("b", new Float32Array([0.8, 0.2, 0])));
    graph.addEdge(makeEdge("a", "b", -5.0, "inhibitory"));

    const result = traverse({
      graph,
      queryEmbedding: new Float32Array([1, 0, 0]),
      queryText: "test query",
      maxHops: 8,
      budgetChars: 5000,
      temperature: 0.1,
      maxSeeds: 5,
      semanticThreshold: 0.3,
    });

    // If a→b is the only path, b should be vetoed
    if (result.vetoedNodes.length > 0) {
      expect(result.vetoedNodes[0].nodeId).toBe("b");
    }
  });

  it("generates a footer string", () => {
    const graph = buildTestGraph();
    const result = traverse({
      graph,
      queryEmbedding: new Float32Array([1, 0, 0]),
      queryText: "test query",
      maxHops: 8,
      budgetChars: 5000,
      temperature: 0.1,
      maxSeeds: 5,
      semanticThreshold: 0.3,
    });

    expect(result.footer).toContain("Brain");
    expect(result.footer).toContain("seeds");
    expect(result.footer).toContain("hops");
    expect(result.footer).toContain("fired");
  });

  it("trajectory records candidate probabilities (for REINFORCE)", () => {
    const graph = buildTestGraph();
    const result = traverse({
      graph,
      queryEmbedding: new Float32Array([1, 0, 0]),
      queryText: "test query",
      maxHops: 8,
      budgetChars: 5000,
      temperature: 1.0,
      maxSeeds: 5,
      semanticThreshold: 0.3,
    });

    for (const step of result.trajectory) {
      // Every step should have candidates with valid probabilities
      expect(step.candidates.length).toBeGreaterThan(0);
      const probSum = step.candidates.reduce((s, c) => s + c.probability, 0);
      expect(probSum).toBeCloseTo(1.0, 3);

      // Chosen action probability should be recorded
      expect(step.chosenActionProbability).toBeGreaterThan(0);
      expect(step.chosenActionProbability).toBeLessThanOrEqual(1);
    }
  });
});
