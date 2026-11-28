include "stdgates.inc";
qubit q;
bit ready = false;
while (!ready) {
  reset q;
  h q;
  ready = measure q;
}
