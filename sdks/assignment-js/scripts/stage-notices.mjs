import { copyFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const packageRoot = fileURLToPath(new URL('..', import.meta.url));
const repositoryRoot = fileURLToPath(new URL('../../..', import.meta.url));

const notices = ['LICENSE', 'NOTICE'];

for (const name of notices) {
  const source = join(repositoryRoot, name);
  if (!existsSync(source)) {
    console.error(`Cannot stage ${name}: ${source} does not exist`);
    process.exit(1);
  }
}
for (const name of notices) copyFileSync(join(repositoryRoot, name), join(packageRoot, name));
