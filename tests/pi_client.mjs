// Exercise Pi's installed adapter without executing the returned tool call.
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";
const [adapter, baseUrl, mode] = process.argv.slice(2);
const { stream } = await import(pathToFileURL(adapter));
const { normalizeContext } = await import(
	new URL("../utils/transcript.js", pathToFileURL(adapter))
);
const model = {
	id: "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
	name: "q4infer",
	api: "openai-completions",
	provider: "q4infer",
	baseUrl,
	input: ["text"],
	reasoning: true,
	contextWindow: 1024,
	maxTokens: 128,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	compat: { supportsUsageInStreaming: true, supportsFinishReason: true },
};
const params = {
	messages: [
		{
			role: "user",
			content: "Use the read tool on file a.",
			timestamp: Date.now(),
		},
	],
	tools: [
		{
			name: "read",
			description: "Read a file",
			parameters: {
				type: "object",
				properties: { path: { type: "string" } },
				required: ["path"],
			},
		},
	],
};
for (let request = 0; request < 2; request++) {
	const result = await stream(model, normalizeContext(params), {
		apiKey: "local",
		temperature: 0,
		maxTokens: 128,
		sessionId: "pi-adapter-check",
	}).result();
	assert.equal(result.stopReason, "toolUse", JSON.stringify(result));
	const call = result.content.find((part) => part.type === "toolCall");
	assert.equal(call?.name, "read");
	assert.equal(call?.arguments.path, "a");
	if (mode === "fixture") {
		assert.equal(
			result.content.find((part) => part.type === "thinking")?.thinking,
			"plan",
		);
		assert.equal(
			result.content.find((part) => part.type === "text")?.text,
			"ok",
		);
	}
	if (request) assert.ok(result.usage.cacheRead > 0);
	console.log(
		JSON.stringify({
			stopReason: result.stopReason,
			call: call.name,
			args: call.arguments,
			cached: result.usage.cacheRead,
		}),
	);
}
