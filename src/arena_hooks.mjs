// Module resolution for the unpacked page, registered by arena.mjs with module.register().
//
// The page resolves its modules through an import map: bare specifiers such as
// "killfield/src/hybrid.js" or "c9/bot/composite.mjs", and browser shims for "node:fs",
// "node:module" and "node:crypto" that C9's code (written for Node) falls back on in a browser.
// These hooks give Node the same map. The shims apply only to importers inside modules/c9/, so
// C9 behaves as it does in the page (no native addon, files from its in-memory table), while
// the Neon loader, which does run its Node branch, still gets the real node: modules.

let scoped, prefix;
let imports = {};
let shims = {};
let c9Prefix = "";

export async function initialize(data) {
  scoped = data.scoped;
  prefix = data.prefix;
  imports = data.imports ?? {};
  shims = data.shims ?? {};
  c9Prefix = data.c9Prefix;
}

export async function resolve(specifier, context, nextResolve) {
  if (scoped && Object.values(scoped).includes(specifier)) {
    return { url: specifier, shortCircuit: true, format: "module" };
  }
  if (scoped && context.parentURL?.startsWith(prefix) && Object.hasOwn(scoped, specifier)) {
    return { url: scoped[specifier], shortCircuit: true, format: "module" };
  }
  if (Object.hasOwn(shims, specifier) && context.parentURL?.startsWith(c9Prefix)) {
    return { url: shims[specifier], shortCircuit: true, format: "module" };
  }
  if (Object.hasOwn(imports, specifier)) {
    return { url: imports[specifier], shortCircuit: true, format: "module" };
  }
  return nextResolve(specifier, context);
}
