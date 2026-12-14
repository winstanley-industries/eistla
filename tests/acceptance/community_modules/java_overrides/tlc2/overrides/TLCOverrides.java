package tlc2.overrides;

public class TLCOverrides implements ITLCOverrides {
  @Override
  public Class<?>[] get() {
    return new Class<?>[] {IOUtils.class};
  }
}
