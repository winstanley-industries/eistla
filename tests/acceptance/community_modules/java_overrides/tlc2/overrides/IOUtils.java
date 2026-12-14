package tlc2.overrides;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import tlc2.value.impl.IntValue;
import tlc2.value.impl.RecordValue;
import tlc2.value.impl.StringValue;
import tlc2.value.impl.TupleValue;
import tlc2.value.impl.Value;
import util.UniqueString;

public class IOUtils {
  private static String readAll(InputStream in) throws IOException {
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    byte[] buf = new byte[4096];
    int n;
    while ((n = in.read(buf)) >= 0) {
      out.write(buf, 0, n);
    }
    return out.toString(StandardCharsets.UTF_8);
  }

  @TLAPlusOperator(identifier = "IOExec", module = "IOUtils", warn = false)
  public static Value ioExec(Value command) throws IOException, InterruptedException {
    TupleValue tuple = (TupleValue) command.toTuple();
    List<String> argv = new ArrayList<>(tuple.elems.length);
    for (Value elem : tuple.elems) {
      argv.add(((StringValue) elem).val.toString());
    }
    Process proc = new ProcessBuilder(argv).start();
    String stdout = readAll(proc.getInputStream());
    String stderr = readAll(proc.getErrorStream());
    int code = proc.waitFor();
    return new RecordValue(
        new UniqueString[] {
          UniqueString.uniqueStringOf("exitValue"),
          UniqueString.uniqueStringOf("stdout"),
          UniqueString.uniqueStringOf("stderr"),
        },
        new Value[] {
          IntValue.gen(code), new StringValue(stdout), new StringValue(stderr),
        },
        false);
  }

  @TLAPlusOperator(identifier = "IOEnv", module = "IOUtils", warn = false)
  public static Value ioEnv() {
    Map<String, String> env = System.getenv();
    UniqueString[] names = new UniqueString[env.size()];
    Value[] vals = new Value[env.size()];
    int idx = 0;
    for (Map.Entry<String, String> entry : env.entrySet()) {
      names[idx] = UniqueString.uniqueStringOf(entry.getKey());
      vals[idx] = new StringValue(entry.getValue());
      idx++;
    }
    return new RecordValue(names, vals, false);
  }
}
