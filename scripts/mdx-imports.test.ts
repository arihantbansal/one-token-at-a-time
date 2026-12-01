import { readdirSync, readFileSync } from "node:fs";
import { expect, test } from "vitest";

// Biome does not lint MDX, so an import a chapter stops using would otherwise stay unnoticed.
const pages = new URL("../src/pages/", import.meta.url);

test.each(readdirSync(pages).filter((f) => f.endsWith(".mdx")))("%s uses every name it imports", (file) => {
	const source = readFileSync(new URL(file, pages), "utf8");
	const statements = [...source.matchAll(/^import\s+([\s\S]*?)\s+from\s+"[^"]+";?$/gm)];
	const names = statements.flatMap(([, clause]) =>
		(clause.match(/^\{([\s\S]*)\}$/)?.[1].split(",") ?? [clause])
			.map(
				(name) =>
					name
						.replace(/^type\s+/, "")
						.split(/\s+as\s+/)
						.pop()
						?.trim() ?? "",
			)
			.filter(Boolean),
	);
	const body = statements.reduce((text, [statement]) => text.replace(statement, ""), source);
	const unused = names.filter((name) => !new RegExp(`\\b${name}\\b`).test(body));
	expect(unused, `remove these unused imports from src/pages/${file}`).toEqual([]);
});
