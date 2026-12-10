// Small syntax highlighter for the languages of the docs: Mojo, Python, shell, OpenQASM and JSON.
// It only wraps pieces of the text in spans, so copying the code gives the same characters.
(function () {
  const words = text => new Set(text.split(' '));
  const PY = 'and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield True False None';
  const LANGUAGES = {
    python: {comment: '#', words: words(PY)},
    mojo: {comment: '#', words: words(PY + ' fn var struct trait raises comptime alias inout owned mut out ref self Self')},
    shell: {comment: '#', words: words('cd make git export if then else fi for do done pip uv python python3 npx claude build/qumo')},
    qasm: {comment: '//', words: words('OPENQASM include qubit bit qreg creg gate measure reset barrier if else for while input output float int uint bool const in break continue pragma')},
    json: {comment: null, words: words('true false null')},
  };
  const ALIAS = {py: 'python', python: 'python', mojo: 'mojo', '🔥': 'mojo', bash: 'shell', sh: 'shell', shell: 'shell', zsh: 'shell', console: 'shell',
                 qasm: 'qasm', openqasm: 'qasm', json: 'json', jsonc: 'json'};

  function highlight(element, name) {
    let language = LANGUAGES[ALIAS[name]];
    const text = element.textContent;
    if (!language && !name && /^\s*OPENQASM/.test(text)) language = LANGUAGES.qasm;
    if (!language) return;   // program output and unknown languages stay plain
    const comment = language.comment === '//' ? '\\/\\/[^\\n]*' : language.comment ? '(?<![\\w$])#[^\\n]*' : '(?!)';
    const token = new RegExp('(' + comment + ')|("""[\\s\\S]*?"""|"(?:\\\\.|[^"\\\\\\n])*"|\'(?:\\\\.|[^\'\\\\\\n])*\')|(\\b\\d+(?:\\.\\d+)?(?:e-?\\d+)?\\b)|((?<![\\w-])--?[A-Za-z][\\w-]*)|([A-Za-z_][\\w\\/]*)', 'g');
    const out = document.createDocumentFragment();
    let last = 0, match;
    while ((match = token.exec(text))) {
      const [all, isComment, isString, isNumber, isFlag, isWord] = match;
      let kind = isComment ? 'c' : isString ? 's' : isNumber ? 'n' : null;
      if (isFlag && language === LANGUAGES.shell) kind = 'f';
      if (isWord) kind = language.words.has(all) ? 'k' : text[token.lastIndex] === '(' ? 'f' : null;
      if (!kind) continue;
      out.append(text.slice(last, match.index));
      const span = document.createElement('span');
      span.className = 'tk-' + kind;
      span.textContent = all;
      out.append(span);
      last = token.lastIndex;
    }
    out.append(text.slice(last));
    element.replaceChildren(out);
  }
  window.highlightCode = highlight;
})();
