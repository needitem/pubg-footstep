using System.IO.Compression;
using System.Text;
using System.Text.RegularExpressions;

namespace FootstepEq;

/// <summary>numpy .npz에서 float32 배열만 읽는다.</summary>
public static partial class Npz
{
    public static Dictionary<string, (int[] Shape, float[] Data)> Load(Stream stream)
    {
        var result = new Dictionary<string, (int[], float[])>();
        using var zip = new ZipArchive(stream, ZipArchiveMode.Read);
        foreach (var entry in zip.Entries)
        {
            using var s = entry.Open();
            using var m = new MemoryStream();
            s.CopyTo(m);
            var b = m.ToArray();
            if (b.Length < 10 || b[0] != 0x93 || Encoding.ASCII.GetString(b, 1, 5) != "NUMPY")
                throw new InvalidDataException($"{entry.Name}은 numpy 배열이 아닙니다.");
            int start = b[6] == 1 ? 10 : 12;
            int length = b[6] == 1 ? BitConverter.ToUInt16(b, 8) : checked((int)BitConverter.ToUInt32(b, 8));
            var head = Encoding.Latin1.GetString(b, start, length);
            if (!head.Contains("'<f4'")) continue;   // 정수 배열(dil)은 쓰지 않는다
            if (head.Contains("'fortran_order': True")) throw new InvalidDataException($"{entry.Name}: 지원하지 않는 배열 순서");
            var shape = ShapePattern().Match(head).Groups[1].Value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                .Where(v => v.Length > 0).Select(int.Parse).ToArray();
            var data = new float[shape.Aggregate(1, (x, y) => x * y)];
            if (b.Length - start - length != data.Length * 4) throw new InvalidDataException($"{entry.Name}: 크기가 맞지 않습니다.");
            Buffer.BlockCopy(b, start + length, data, 0, data.Length * 4);
            if (data.Any(v => !float.IsFinite(v))) throw new InvalidDataException($"{entry.Name}: 유한하지 않은 값이 있습니다.");
            result[Path.GetFileNameWithoutExtension(entry.FullName)] = (shape, data);
        }
        return result;
    }

    public static Dictionary<string, (int[] Shape, float[] Data)> LoadEmbedded(string name)
    {
        using var s = typeof(Npz).Assembly.GetManifestResourceStream(name) ?? throw new FileNotFoundException($"모델 {name}이 실행 파일에 없습니다.");
        return Load(s);
    }

    public static float[] Get(this Dictionary<string, (int[] Shape, float[] Data)> z, string name, params int[] shape) =>
        z.TryGetValue(name, out var v) && v.Shape.SequenceEqual(shape) ? v.Data : throw new InvalidDataException($"모델의 {name} 크기가 코드와 다릅니다.");

    [GeneratedRegex(@"'shape':\s*\(([^)]*)\)")]
    private static partial Regex ShapePattern();
}
